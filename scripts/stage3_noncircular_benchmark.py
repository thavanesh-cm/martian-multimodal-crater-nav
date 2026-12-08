from pathlib import Path
import copy
import csv
import json
import random
import time

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, label as cc_label
from scipy.stats import wilcoxon
import torch
from ultralytics import YOLO

from phase3_navigation_engine import (
    PATCHES_CSV,
    DEFAULT_WEIGHTS as WEIGHTS_640,
    load_hirise_patch,
    plan_route,
    densify_path,
)
from stage1_annotate_hirise_gt import GT_DIR, poly_to_mask
from stage2b_upgrade_perception import classify_azimuthal_concavity_v2

# ==============================================================================
# STAGE 3: NON-CIRCULAR BENCHMARK (100 REGIONAL + 50 CRATER STRESS + FIXED SWEEPS)
# ==============================================================================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

WEIGHTS_1024 = Path("stage2b_upgrade_outputs/yolo11s_seg_1024_hirise_aug/weights/best.pt").resolve()
OUT_DIR = Path("stage3_benchmark_outputs").resolve()
OUT_DIR.mkdir(exist_ok=True)

PLANNER_ORDER = [
    "Binary_Occupancy",     # Honest label: conservative binary DEM occupancy baseline (>=15 deg + 18m wall)
    "Geo_Continuous",       # Continuous DEM slope costmap (no YOLO semantics)
    "Semantic_2D_Only",     # All YOLO masks blocked (no 3D DEM slope or concavity awareness)
    "BBox_DEM_Fusion",      # Azimuthal 3D-gated bounding boxes + continuous DEM fusion
    "Proposed_MultiModal",  # Azimuthal 3D-gated tight polygons + continuous DEM fusion
]

STAGE3_CFG = {
    "imgsz": 1024,
    "conf": 0.25,
    "tile_overlap": 0.12,
    "min_crater_area_m2": 30.0,
    "max_crater_frac": 0.25,
    "min_solidity": 0.72,
    "sigma_m": 2.0,              # Planner DEM Gaussian smoothing (meters)
    "gt_sigma_m": 1.5,           # Independent ground-truth DEM slope smoothing (meters)
    "max_safe_slope_deg": 25.0,  # Physical rover kinematic tipping limit (ground truth)
    "planner_lethal_deg": 22.5,  # Conservative planner cutoff on smoothed DEM (no peeking at GT!)
    "steep_warn_deg": 20.0,      # High-risk steep terrain clearance reference
    "geo_bin_slope_deg": 15.0,   # Binary Occupancy baseline slope cutoff
    "buffer_radius_m": 18.0,     # Radial semantic/binary buffer (meters)
    "rover_radius_m": 2.0,       # Physical rover half-width + margin (meters)
    "downsample": 4,             # Conservative 4x4 max-pooling factor
    "penalty_P": 3.5,            # Modified A* quadratic terrain penalty
    "heuristic_w": 1.25,         # Weighted A* heuristic inflation
    "savgol_window": 11,         # Savitzky-Golay smoothing window
    "savgol_poly": 3,            # Savitzky-Golay polynomial order
}


def warmup_multiscale(model: YOLO, imgsz: int, device: str, runs: int = 2):
    dummy = [np.zeros((560, 560, 3), dtype=np.uint8) for _ in range(4)] + [
        np.zeros((1000, 1000, 3), dtype=np.uint8)
    ]
    for _ in range(runs):
        model.predict(dummy, imgsz=imgsz, conf=0.25, device=device, verbose=False)
    if device == "mps" and torch.backends.mps.is_available():
        torch.mps.synchronize()


def build_frozen_gt_layer(pid: str, patch: dict, cfg: dict) -> dict:
    """Build completely YOLO-blind ground-truth physical slope & Stage 1 GT crater layers."""
    dem = patch["dem"]
    dx, dy = patch["dx"], patch["dy"]
    h, w = dem.shape

    dem_gt = gaussian_filter(dem, sigma=(cfg["gt_sigma_m"] / dy, cfg["gt_sigma_m"] / dx))
    gy, gx = np.gradient(dem_gt, dy, dx)
    gt_slope_deg = np.degrees(np.arctan(np.hypot(gx, gy))).astype(np.float32)

    phys_lethal_25 = gt_slope_deg >= cfg["max_safe_slope_deg"]
    phys_steep_20 = gt_slope_deg >= cfg["steep_warn_deg"]
    phys_clr_25_m = (
        distance_transform_edt(~phys_lethal_25, sampling=(dy, dx)).astype(np.float32)
        if np.any(phys_lethal_25)
        else np.full((h, w), 999.0, dtype=np.float32)
    )
    phys_clr_20_m = (
        distance_transform_edt(~phys_steep_20, sampling=(dy, dx)).astype(np.float32)
        if np.any(phys_steep_20)
        else np.full((h, w), 999.0, dtype=np.float32)
    )

    data = json.loads((GT_DIR / f"{pid}_gt.json").read_text())
    gt_all_mask = np.zeros((h, w), dtype=bool)
    gt_haz_all_mask = np.zeros((h, w), dtype=bool)
    gt_haz_rover_mask = np.zeros((h, w), dtype=bool)
    gt_shal_mask = np.zeros((h, w), dtype=bool)
    gt_haz_list = []

    for c in data["craters"]:
        m = poly_to_mask(c["polygon_xy"], h, w)
        gt_all_mask |= m
        if c["hazardous"]:
            gt_haz_all_mask |= m
            gt_haz_list.append({
                "mask": m,
                "diam_m": float(c["diam_m"]),
                "bowl_depth_m": float(c["bowl_depth_m"]),
                "rim_slope_p95": float(c["rim_slope_p95"]),
            })
            if 15.0 <= float(c["diam_m"]) <= 200.0:
                gt_haz_rover_mask |= m
        else:
            gt_shal_mask |= m

    gt_haz_clr_m = (
        distance_transform_edt(~gt_haz_all_mask, sampling=(dy, dx)).astype(np.float32)
        if np.any(gt_haz_all_mask)
        else np.full((h, w), 999.0, dtype=np.float32)
    )

    return {
        "gt_slope_deg": gt_slope_deg,
        "phys_lethal_25": phys_lethal_25,
        "phys_clr_25_m": phys_clr_25_m,
        "phys_clr_20_m": phys_clr_20_m,
        "gt_all_mask": gt_all_mask,
        "gt_haz_all_mask": gt_haz_all_mask,
        "gt_haz_rover_mask": gt_haz_rover_mask,
        "gt_shal_mask": gt_shal_mask,
        "gt_haz_clr_m": gt_haz_clr_m,
        "n_gt_all": len(data["craters"]),
        "n_gt_haz": len(gt_haz_list),
        "n_gt_haz_rover": sum(1 for g in gt_haz_list if 15.0 <= g["diam_m"] <= 200.0),
    }


def extract_multiscale_instances(model: YOLO, opt_rgb: np.ndarray, dx: float, dy: float, cfg: dict, device: str):
    """Multi-scale (1x + 2x2) YOLO11s-seg inference + solidity filter + mask-IoU NMS."""
    h, w = opt_rgb.shape[:2]
    ov = cfg["tile_overlap"]
    th = int(round(h * (0.5 + ov * 0.5)))
    tw = int(round(w * (0.5 + ov * 0.5)))
    windows = [
        (0, 0, th, tw),
        (0, w - tw, th, tw),
        (h - th, 0, th, tw),
        (h - th, w - tw, th, tw),
        (0, 0, h, w),
    ]
    tiles = [opt_rgb[r0:r0 + wh, c0:c0 + ww] for (r0, c0, wh, ww) in windows]

    if device == "mps" and torch.backends.mps.is_available():
        torch.mps.synchronize()
    t0 = time.perf_counter()
    results = model.predict(tiles, imgsz=cfg["imgsz"], conf=cfg["conf"], device=device, verbose=False)
    if device == "mps" and torch.backends.mps.is_available():
        torch.mps.synchronize()
    infer_ms = (time.perf_counter() - t0) * 1000.0

    min_area_px = cfg["min_crater_area_m2"] / (dx * dy)
    max_area_px = cfg["max_crater_frac"] * (h * w)
    raw_cands = []

    for (r0, c0, wh, ww), res in zip(windows, results):
        if res.masks is None or len(res.masks.xy) == 0:
            continue
        boxes = res.boxes.xyxy.cpu().numpy()
        scores = res.boxes.conf.cpu().numpy()

        for poly, box, sc in zip(res.masks.xy, boxes, scores):
            if len(poly) < 4:
                continue
            pts = np.round(poly).astype(np.int32)
            pts[:, 0] = np.clip(pts[:, 0] + c0, 0, w - 1)
            pts[:, 1] = np.clip(pts[:, 1] + r0, 0, h - 1)

            m_u8 = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(m_u8, [pts], 1)
            m_poly = m_u8.astype(bool)
            area_px = int(m_poly.sum())
            if area_px < min_area_px or area_px > max_area_px:
                continue

            ys, xs = np.where(m_poly)
            bw = int(xs.max() - xs.min() + 1)
            bh = int(ys.max() - ys.min() + 1)
            extent = area_px / max(bw * bh, 1)
            aspect = max(bw, bh) / max(min(bw, bh), 1)
            if aspect > 2.4:
                continue
            if area_px > 12000 and extent > 0.86:
                continue

            hull = cv2.convexHull(pts.reshape(-1, 1, 2))
            solidity = area_px / max(float(cv2.contourArea(hull)), 1.0)
            if solidity < cfg["min_solidity"]:
                continue

            x1 = max(0, int(round(box[0] + c0)))
            y1 = max(0, int(round(box[1] + r0)))
            x2 = min(w, int(round(box[2] + c0)))
            y2 = min(h, int(round(box[3] + r0)))
            m_box = np.zeros((h, w), dtype=bool)
            m_box[y1:y2, x1:x2] = True

            raw_cands.append({
                "mask": m_poly,
                "bbox_mask": m_box,
                "pts": pts,
                "score": float(sc),
                "area_px": area_px,
                "diam_m": float(2.0 * np.sqrt(area_px * dx * dy / np.pi)),
            })

    raw_cands.sort(key=lambda d: d["score"], reverse=True)
    kept = []
    for cand in raw_cands:
        dup = False
        for k in kept:
            inter = int(np.logical_and(cand["mask"], k["mask"]).sum())
            if inter == 0:
                continue
            union = cand["area_px"] + k["area_px"] - inter
            iou = inter / max(union, 1)
            ratio_area = min(cand["area_px"], k["area_px"]) / max(cand["area_px"], k["area_px"])
            if iou > 0.35 or (inter / max(min(cand["area_px"], k["area_px"]), 1) > 0.78 and ratio_area > 0.45):
                dup = True
                break
        if not dup:
            kept.append(cand)

    return kept, infer_ms


def build_stage3_costmaps(patch: dict, instances: list, cfg: dict) -> dict:
    """Build all 5 planner costmaps using ONLY planner-side smoothed DEM + Azimuthal 3D Gate."""
    dem = patch["dem"]
    dx, dy = patch["dx"], patch["dy"]
    h, w = dem.shape

    t_geo = time.perf_counter()
    dem_smooth = gaussian_filter(dem, sigma=(cfg["sigma_m"] / dy, cfg["sigma_m"] / dx))
    dz_dy, dz_dx = np.gradient(dem_smooth, dy, dx)
    slope_deg = np.degrees(np.arctan(np.hypot(dz_dx, dz_dy))).astype(np.float32)
    geo_ms = (time.perf_counter() - t_geo) * 1000.0

    t_fus = time.perf_counter()
    all_poly_union = np.zeros((h, w), dtype=bool)
    haz_poly_union = np.zeros((h, w), dtype=bool)
    haz_bbox_union = np.zeros((h, w), dtype=bool)
    shal_poly_union = np.zeros((h, w), dtype=bool)
    n_pred_haz = 0
    n_pred_rej = 0

    for inst in instances:
        m = inst["mask"]
        all_poly_union |= m
        is_conc, is_haz = classify_azimuthal_concavity_v2(dem_smooth, slope_deg, m, dx, dy)
        if is_haz:
            haz_poly_union |= m
            haz_bbox_union |= inst["bbox_mask"]
            n_pred_haz += 1
        else:
            shal_poly_union |= m
            if not is_conc:
                n_pred_rej += 1

    def radial_buffer(mask_bool: np.ndarray, radius_m: float):
        if not np.any(mask_bool):
            return np.zeros((h, w), dtype=np.float32)
        dist_m = distance_transform_edt(~mask_bool, sampling=(dy, dx))
        return np.clip(1.0 - (dist_m / radius_m), 0.0, 1.0).astype(np.float32)

    slope_cost = np.clip(slope_deg / cfg["max_safe_slope_deg"], 0.0, 1.0).astype(np.float32)
    # Planner-side lethal slope (ZERO peeking at gt_slope_deg)
    base_lethal_slope = slope_deg >= cfg["planner_lethal_deg"]
    rover_margin_geo = (
        distance_transform_edt(~base_lethal_slope, sampling=(dy, dx)) < cfg["rover_radius_m"]
        if np.any(base_lethal_slope)
        else np.zeros((h, w), dtype=bool)
    )

    # 1) Binary_Occupancy (conservative binary DEM proxy)
    geo_bin_core = slope_deg >= cfg["geo_bin_slope_deg"]
    b1_dist = distance_transform_edt(~geo_bin_core, sampling=(dy, dx)) if np.any(geo_bin_core) else np.full((h, w), 1e6)
    b1_lethal = b1_dist <= cfg["buffer_radius_m"]
    b1_cost = np.where(b1_lethal, 1.0, 0.0).astype(np.float32)

    # 2) Geo_Continuous (continuous DEM slope only, no YOLO)
    b2_lethal = base_lethal_slope | rover_margin_geo
    b2_cost = np.where(b2_lethal, 1.0, slope_cost).astype(np.float32)

    # 3) Semantic_2D_Only (all 2D YOLO masks blocked, no DEM awareness)
    b3_buf = radial_buffer(all_poly_union, cfg["buffer_radius_m"])
    b3_lethal = all_poly_union
    b3_cost = np.where(b3_lethal, 1.0, b3_buf).astype(np.float32)

    # 4) BBox_DEM_Fusion (3D-gated bounding boxes + continuous DEM)
    b4_buf = radial_buffer(haz_bbox_union, cfg["buffer_radius_m"])
    b4_lethal = base_lethal_slope | rover_margin_geo | haz_bbox_union
    b4_cost = np.where(b4_lethal, 1.0, np.maximum(slope_cost, b4_buf)).astype(np.float32)

    # 5) Proposed_MultiModal (3D-gated tight polygons + continuous DEM)
    prop_buf = radial_buffer(haz_poly_union, cfg["buffer_radius_m"])
    prop_lethal = base_lethal_slope | rover_margin_geo | haz_poly_union
    prop_cost = np.where(prop_lethal, 1.0, np.maximum(slope_cost, prop_buf)).astype(np.float32)

    fusion_ms = (time.perf_counter() - t_fus) * 1000.0

    return {
        "slope_deg": slope_deg,
        "all_poly_union": all_poly_union,
        "haz_poly_union": haz_poly_union,
        "shal_poly_union": shal_poly_union,
        "n_pred_total": len(instances),
        "n_pred_haz": n_pred_haz,
        "n_pred_rej": n_pred_rej,
        "geo_ms": geo_ms,
        "fusion_ms": fusion_ms,
        "planners": {
            "Binary_Occupancy":    (b1_cost, b1_lethal),
            "Geo_Continuous":      (b2_cost, b2_lethal),
            "Semantic_2D_Only":    (b3_cost, b3_lethal),
            "BBox_DEM_Fusion":     (b4_cost, b4_lethal),
            "Proposed_MultiModal": (prop_cost, prop_lethal),
        },
    }


def evaluate_against_frozen_gt(path_rc: np.ndarray, patch: dict, gt: dict, start_rc: tuple, goal_rc: tuple) -> dict:
    """Strictly non-circular evaluation against independent Stage 1 GT craters & raw DEM slopes."""
    dx, dy = patch["dx"], patch["dy"]
    h, w = patch["dem"].shape

    dense = densify_path(path_rc, step_px=1.0)
    diffs_m = np.column_stack([np.diff(dense[:, 0]) * dy, np.diff(dense[:, 1]) * dx])
    seg_lens = np.hypot(diffs_m[:, 0], diffs_m[:, 1])
    path_len_m = float(np.sum(seg_lens))

    straight_m = float(np.hypot((goal_rc[0] - start_rc[0]) * dy, (goal_rc[1] - start_rc[1]) * dx))
    detour_pct = 100.0 * (path_len_m - straight_m) / max(straight_m, 1e-6)

    rr = np.clip(np.round(dense[:, 0]).astype(int), 0, h - 1)
    cc = np.clip(np.round(dense[:, 1]).astype(int), 0, w - 1)

    gt_slopes = gt["gt_slope_deg"][rr, cc]
    tipping_col = bool(np.any(gt["phys_lethal_25"][rr, cc]))
    min_clr_25_m = float(np.min(gt["phys_clr_25_m"][rr, cc]))
    min_clr_20_m = float(np.min(gt["phys_clr_20_m"][rr, cc]))
    max_slope_deg = float(np.max(gt_slopes))
    mean_slope_deg = float(np.mean(gt_slopes))

    # Non-circular GT crater intrusion (measured strictly against independent Stage 1 GT masks)
    gt_haz_intr_m = float(np.sum(seg_lens[gt["gt_haz_all_mask"][rr[:-1], cc[:-1]]]))
    gt_rov_intr_m = float(np.sum(seg_lens[gt["gt_haz_rover_mask"][rr[:-1], cc[:-1]]]))
    gt_shal_cross_m = float(np.sum(seg_lens[gt["gt_shal_mask"][rr[:-1], cc[:-1]]]))
    min_gt_haz_clr_m = float(np.min(gt["gt_haz_clr_m"][rr, cc]))

    # Slope-weighted traversal energy proxy: sum ds * (1 + tan(theta))
    energy_proxy_m = float(np.sum(seg_lens * (1.0 + np.tan(np.radians(gt_slopes[:-1])))))

    # Discrete curvature -> minimum turning radius
    xy_m = np.column_stack([path_rc[:, 1] * dx, path_rc[:, 0] * dy])
    if len(xy_m) >= 5:
        dx1 = np.gradient(xy_m[:, 0])
        dy1 = np.gradient(xy_m[:, 1])
        ddx = np.gradient(dx1)
        ddy = np.gradient(dy1)
        denom = np.power(dx1**2 + dy1**2, 1.5)
        valid_k = denom > 1e-3
        kappa = np.zeros_like(denom)
        kappa[valid_k] = np.abs(dx1[valid_k] * ddy[valid_k] - dy1[valid_k] * ddx[valid_k]) / denom[valid_k]
        max_curv = float(np.percentile(kappa, 98))
        min_turn_r_m = float(1.0 / max_curv) if max_curv > 1e-4 else 999.9
    else:
        max_curv, min_turn_r_m = 0.0, 999.9

    return {
        "path_len_m": round(path_len_m, 2),
        "straight_m": round(straight_m, 2),
        "detour_pct": round(detour_pct, 2),
        "energy_proxy_m": round(energy_proxy_m, 2),
        "min_clr_25_m": round(min(min_clr_25_m, 999.0), 2),
        "min_clr_20_m": round(min(min_clr_20_m, 999.0), 2),
        "min_gt_haz_clr_m": round(min(min_gt_haz_clr_m, 999.0), 2),
        "max_slope_deg": round(max_slope_deg, 2),
        "mean_slope_deg": round(mean_slope_deg, 2),
        "gt_haz_intr_m": round(gt_haz_intr_m, 2),
        "gt_rov_intr_m": round(gt_rov_intr_m, 2),
        "gt_shal_cross_m": round(gt_shal_cross_m, 2),
        "max_curv_inv_m": round(max_curv, 4),
        "min_turn_r_m": round(min(min_turn_r_m, 999.9), 2),
        "tipping_col": tipping_col,
    }


def sample_gt_blind_routes(patch: dict, gt: dict, n_routes: int, rng: np.random.Generator,
                           require_gt_haz_chord: bool = False, min_dist_m: float = 350.0, max_dist_m: float = 900.0):
    """Sample routes using ONLY frozen Stage 1 GT (100% blind to YOLO predictions)."""
    h, w = patch["dem"].shape
    dx, dy = patch["dx"], patch["dy"]
    margin = 45

    gt_oracle_lethal = gt["phys_lethal_25"] | gt["gt_haz_all_mask"]
    labeled, n_comp = cc_label(~gt_oracle_lethal)
    if n_comp == 0:
        return []
    comp_sizes = np.bincount(labeled.ravel())
    comp_sizes[0] = 0
    main_comp = int(np.argmax(comp_sizes))

    # Endpoints strictly on safe flat GT terrain, clear of steep slopes & all GT craters
    endpoint_pool = (
        (labeled == main_comp)
        & (gt["gt_slope_deg"] < 14.0)
        & (gt["phys_clr_25_m"] >= 14.0)
        & (~gt["gt_all_mask"])
        & (gt["gt_haz_clr_m"] >= 12.0)
    )
    endpoint_pool[:margin, :] = False
    endpoint_pool[h - margin:, :] = False
    endpoint_pool[:, :margin] = False
    endpoint_pool[:, w - margin:] = False

    # Prefer endpoints also clear of 15-deg binary walls when plenty exist, so Binary_Occupancy isn't trapped at start
    bin_core = gt["gt_slope_deg"] >= STAGE3_CFG["geo_bin_slope_deg"]
    bin_wall = distance_transform_edt(~bin_core, sampling=(dy, dx)) <= STAGE3_CFG["buffer_radius_m"] if np.any(bin_core) else np.zeros((h, w), dtype=bool)
    pts = np.argwhere(endpoint_pool & (~bin_wall))
    if len(pts) < 250:
        pts = np.argwhere(endpoint_pool)
    if len(pts) < 200:
        return []

    oracle_cost = np.where(gt_oracle_lethal, 1.0, np.clip(gt["gt_slope_deg"] / 25.0, 0.0, 1.0)).astype(np.float32)

    routes = []
    attempts = 0
    max_attempts = n_routes * (600 if require_gt_haz_chord else 100)
    while len(routes) < n_routes and attempts < max_attempts:
        attempts += 1
        i, j = rng.integers(0, len(pts), size=2)
        sr, sc = int(pts[i, 0]), int(pts[i, 1])
        gr, gc = int(pts[j, 0]), int(pts[j, 1])
        dist_m = float(np.hypot((gr - sr) * dy, (gc - sc) * dx))
        if not (min_dist_m <= dist_m <= max_dist_m):
            continue

        t = np.linspace(0.0, 1.0, 220)
        lr = np.clip(np.round(sr + t * (gr - sr)).astype(int), 0, h - 1)
        lc = np.clip(np.round(sc + t * (gc - sc)).astype(int), 0, w - 1)
        chord_gt_haz_rov = bool(np.any(gt["gt_haz_rover_mask"][lr, lc]))
        chord_gt_haz_all = bool(np.any(gt["gt_haz_all_mask"][lr, lc]))

        if require_gt_haz_chord and not chord_gt_haz_rov:
            continue

        # Verify route is physically solvable on GT oracle (zero peeking at YOLO!)
        p_test, _, _, _ = plan_route(oracle_cost, gt_oracle_lethal, (sr, sc), (gr, gc), STAGE3_CFG)
        if p_test is None:
            continue

        routes.append({
            "start_rc": (sr, sc),
            "goal_rc": (gr, gc),
            "straight_m": round(dist_m, 2),
            "chord_gt_haz_all": chord_gt_haz_all,
            "chord_gt_haz_rov": chord_gt_haz_rov,
            "chord_gt_shal": bool(np.any(gt["gt_shal_mask"][lr, lc])),
            "chord_gt_steep": bool(np.any(gt["gt_slope_deg"][lr, lc] >= 20.0)),
        })
    return routes


def execute_route_suite(route_bank: list, loaded_patches: dict, suite_name: str):
    """Run all 5 planners on a route bank and evaluate strictly against frozen Stage 1 GT."""
    trial_rows = []
    for rid, pid, rt in route_bank:
        entry = loaded_patches[pid]
        patch, gt, maps, infer_ms = entry["patch"], entry["gt"], entry["maps"], entry["infer_ms"]
        region = entry["meta"]["Region"]
        sr_rc, gr_rc = rt["start_rc"], rt["goal_rc"]

        for pname in PLANNER_ORDER:
            cmap_arr, lmask = maps["planners"][pname]
            path, a_ms, sm_ms, fb = plan_route(cmap_arr, lmask, sr_rc, gr_rc, STAGE3_CFG)
            if path is None:
                trial_rows.append({
                    "Suite": suite_name, "Route_ID": rid, "Region": region, "Patch_ID": pid, "Planner": pname,
                    "Start_R": sr_rc[0], "Start_C": sr_rc[1], "Goal_R": gr_rc[0], "Goal_C": gr_rc[1],
                    "Chord_GT_Haz_Rov": rt["chord_gt_haz_rov"], "Chord_GT_Shal": rt["chord_gt_shal"],
                    "Path_Found": False, "Safe_Success": False, "Tipping_Col": False,
                    "GT_Crater_Intr_Flag": False, "GT_Rov_Intr_Flag": False,
                    "Path_Len_m": np.nan, "Straight_m": rt["straight_m"], "Detour_Pct": np.nan,
                    "Energy_Proxy_m": np.nan, "Min_Clr_25_m": np.nan, "Min_Clr_20_m": np.nan,
                    "Min_GT_Haz_Clr_m": np.nan, "Max_Slope_deg": np.nan, "Mean_Slope_deg": np.nan,
                    "GT_Haz_Intr_m": np.nan, "GT_Rov_Intr_m": np.nan, "GT_Shal_Cross_m": np.nan,
                    "Min_Turn_R_m": np.nan, "AStar_ms": round(a_ms, 2), "Smooth_ms": 0.0, "Smooth_Fallback": False,
                })
            else:
                m = evaluate_against_frozen_gt(path, patch, gt, sr_rc, gr_rc)
                c_flag = m["gt_haz_intr_m"] > 0.0
                r_flag = m["gt_rov_intr_m"] > 0.0
                safe_ok = (not m["tipping_col"]) and (not c_flag)
                trial_rows.append({
                    "Suite": suite_name, "Route_ID": rid, "Region": region, "Patch_ID": pid, "Planner": pname,
                    "Start_R": sr_rc[0], "Start_C": sr_rc[1], "Goal_R": gr_rc[0], "Goal_C": gr_rc[1],
                    "Chord_GT_Haz_Rov": rt["chord_gt_haz_rov"], "Chord_GT_Shal": rt["chord_gt_shal"],
                    "Path_Found": True, "Safe_Success": safe_ok, "Tipping_Col": m["tipping_col"],
                    "GT_Crater_Intr_Flag": c_flag, "GT_Rov_Intr_Flag": r_flag,
                    "Path_Len_m": m["path_len_m"], "Straight_m": m["straight_m"], "Detour_Pct": m["detour_pct"],
                    "Energy_Proxy_m": m["energy_proxy_m"], "Min_Clr_25_m": m["min_clr_25_m"],
                    "Min_Clr_20_m": m["min_clr_20_m"], "Min_GT_Haz_Clr_m": m["min_gt_haz_clr_m"],
                    "Max_Slope_deg": m["max_slope_deg"], "Mean_Slope_deg": m["mean_slope_deg"],
                    "GT_Haz_Intr_m": m["gt_haz_intr_m"], "GT_Rov_Intr_m": m["gt_rov_intr_m"],
                    "GT_Shal_Cross_m": m["gt_shal_cross_m"], "Min_Turn_R_m": m["min_turn_r_m"],
                    "AStar_ms": round(a_ms, 2), "Smooth_ms": round(sm_ms, 2), "Smooth_Fallback": fb,
                })
    return trial_rows


def summarize_suite(trial_rows: list, title: str, csv_stem: str):
    """Print & save summary table + paired Wilcoxon signed-rank tests."""
    def ms_str(vals):
        arr = np.array([v for v in vals if v is not None and np.isfinite(v)], dtype=float)
        return f"{np.mean(arr):.2f} ± {np.std(arr):.2f}" if len(arr) else "N/A"

    by_p = {p: [r for r in trial_rows if r["Planner"] == p] for p in PLANNER_ORDER}
    prop_map = {r["Route_ID"]: r for r in by_p["Proposed_MultiModal"]}
    n_routes = len(by_p["Proposed_MultiModal"])

    print("\n" + "=" * 124)
    print(f"{title} (N = {n_routes} ROUTES | EVALUATED STRICTLY AGAINST FROZEN STAGE 1 GT)")
    print("=" * 124)

    summary_rows = []
    for p in PLANNER_ORDER:
        rp = by_p[p]
        found = [r for r in rp if r["Path_Found"]]
        n = max(len(rp), 1)
        f_pct = 100.0 * len(found) / n
        s_pct = 100.0 * sum(1 for r in rp if r["Safe_Success"]) / n
        t_pct = 100.0 * sum(1 for r in rp if r["Tipping_Col"]) / n
        c_pct = 100.0 * sum(1 for r in rp if r["GT_Crater_Intr_Flag"]) / n
        mean_intr_m = float(np.mean([r["GT_Haz_Intr_m"] for r in found])) if found else np.nan

        row = {
            "Planner": p, "N": n,
            "Path_Found_%": round(f_pct, 1),
            "Safe_Success_%": round(s_pct, 1),
            "Tipping_Col_%": round(t_pct, 1),
            "GT_Crater_Intr_%": round(c_pct, 1),
            "GT_Crater_Intr_m_Mean": round(mean_intr_m, 2) if np.isfinite(mean_intr_m) else np.nan,
            "Detour_%": ms_str([r["Detour_Pct"] for r in found]),
            "Energy_m": ms_str([r["Energy_Proxy_m"] for r in found]),
            "MaxSlope_deg": ms_str([r["Max_Slope_deg"] for r in found]),
            "MinTurnR_m": ms_str([r["Min_Turn_R_m"] for r in found]),
            "AStar_ms": ms_str([r["AStar_ms"] for r in rp]),
        }
        summary_rows.append(row)
        print(
            f"  {p:20s} | Found={f_pct:5.1f}% | Safe={s_pct:5.1f}% | TipCol={t_pct:4.1f}% | "
            f"GT_CratIn={c_pct:4.1f}% ({mean_intr_m:5.2f}m) | Detour={row['Detour_%']:13s} | "
            f"MaxSlp={row['MaxSlope_deg']:12s} | A*={row['AStar_ms']:11s}ms"
        )

    with open(OUT_DIR / f"{csv_stem}_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=summary_rows[0].keys())
        w.writeheader()
        w.writerows(summary_rows)

    print(f"\n--- Paired Wilcoxon Signed-Rank Tests ({csv_stem}: Proposed_MultiModal vs. Baselines) ---")
    w_rows = []
    for base in PLANNER_ORDER[:-1]:
        for metric in ["Detour_Pct", "Energy_Proxy_m", "Max_Slope_deg", "GT_Haz_Intr_m", "Min_GT_Haz_Clr_m"]:
            vp, vb, diffs = [], [], []
            for r in by_p[base]:
                rp = prop_map[r["Route_ID"]]
                if r["Path_Found"] and rp["Path_Found"]:
                    a, b = float(rp[metric]), float(r[metric])
                    if np.isfinite(a) and np.isfinite(b):
                        vp.append(a); vb.append(b); diffs.append(a - b)
            nz = np.array([d for d in diffs if abs(d) > 1e-6])
            pval = float(wilcoxon(nz)[1]) if len(nz) >= 5 else np.nan
            w_rows.append({
                "Suite": csv_stem, "Baseline": base, "Metric": metric,
                "N_Paired": len(diffs), "N_NonZero": len(nz),
                "Proposed_Mean": round(float(np.mean(vp)), 3) if vp else np.nan,
                "Baseline_Mean": round(float(np.mean(vb)), 3) if vb else np.nan,
                "Diff_PropMinusBase": round(float(np.mean(diffs)), 3) if diffs else np.nan,
                "Wilcoxon_p": f"{pval:.4e}" if np.isfinite(pval) else "N/A",
            })
            if len(nz) >= 5:
                print(
                    f"  vs {base:17s} | {metric:16s} | N={len(diffs):3d} (nz={len(nz):2d}) | "
                    f"Prop={np.mean(vp):6.2f} vs Base={np.mean(vb):6.2f} | p={pval:.3e}"
                )

    with open(OUT_DIR / f"{csv_stem}_wilcoxon.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=w_rows[0].keys())
        w.writeheader()
        w.writerows(w_rows)


def profile_hardware_backends(sample_patch: dict):
    """Profile honest 5-tile multi-scale latency across MPS, PyTorch CPU, and ONNX CPU (640px & 1024px)."""
    print("\n" + "=" * 124)
    print("STAGE 3D: HONEST HARDWARE LATENCY BENCHMARK (5-TILE MULTI-SCALE: M4 MPS vs. PyTorch CPU vs. ONNX CPU)")
    print("=" * 124)

    opt_rgb = sample_patch["opt_rgb"]
    h, w = opt_rgb.shape[:2]
    ov = STAGE3_CFG["tile_overlap"]
    th, tw = int(round(h * (0.5 + ov * 0.5))), int(round(w * (0.5 + ov * 0.5)))
    windows = [(0, 0, th, tw), (0, w - tw, th, tw), (h - th, 0, th, tw), (h - th, w - tw, th, tw), (0, 0, h, w)]
    tiles = [opt_rgb[r0:r0 + wh, c0:c0 + ww] for (r0, c0, wh, ww) in windows]

    try:
        import onnxruntime as ort
        has_ort = True
    except ImportError:
        has_ort = False

    hw_rows = []
    for label, w_path, imgsz in [
        ("YOLO11s-seg (640px)",  WEIGHTS_640,  640),
        ("YOLO11s-seg (1024px)", WEIGHTS_1024, 1024),
    ]:
        m = YOLO(str(w_path))
        # 1. MPS GPU proxy
        if torch.backends.mps.is_available():
            m.predict(tiles, imgsz=imgsz, conf=0.25, device="mps", verbose=False)
            torch.mps.synchronize()
            ts = []
            for _ in range(5):
                torch.mps.synchronize()
                t0 = time.perf_counter()
                m.predict(tiles, imgsz=imgsz, conf=0.25, device="mps", verbose=False)
                torch.mps.synchronize()
                ts.append((time.perf_counter() - t0) * 1000.0)
            mps_m, mps_s = float(np.mean(ts)), float(np.std(ts))
        else:
            mps_m, mps_s = np.nan, np.nan

        # 2. PyTorch CPU
        m.predict(tiles, imgsz=imgsz, conf=0.25, device="cpu", verbose=False)
        ts_cpu = []
        for _ in range(3):
            t0 = time.perf_counter()
            m.predict(tiles, imgsz=imgsz, conf=0.25, device="cpu", verbose=False)
            ts_cpu.append((time.perf_counter() - t0) * 1000.0)
        cpu_m, cpu_s = float(np.mean(ts_cpu)), float(np.std(ts_cpu))

        # 3. ONNX Runtime CPU (5 sequential tiles matching single-batch edge deployment)
        onnx_m, onnx_s, onnx_mb = np.nan, np.nan, np.nan
        if has_ort:
            onnx_file = w_path.with_suffix(".onnx")
            if not onnx_file.exists():
                onnx_file = Path(m.export(format="onnx", imgsz=imgsz, opset=17, simplify=False))
            onnx_mb = onnx_file.stat().st_size / (1024 * 1024)
            sess = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
            in_name = sess.get_inputs()[0].name
            onnx_inputs = [
                cv2.resize(t, (imgsz, imgsz)).transpose(2, 0, 1)[None].astype(np.float32) / 255.0
                for t in tiles
            ]
            for x in onnx_inputs[:2]:
                sess.run(None, {in_name: x})
            ts_ort = []
            for _ in range(3):
                t0 = time.perf_counter()
                for x in onnx_inputs:
                    sess.run(None, {in_name: x})
                ts_ort.append((time.perf_counter() - t0) * 1000.0)
            onnx_m, onnx_s = float(np.mean(ts_ort)), float(np.std(ts_ort))

        row = {
            "Model": label, "imgsz": imgsz,
            "MPS_5Tile_ms": f"{mps_m:.1f} ± {mps_s:.1f}" if np.isfinite(mps_m) else "N/A",
            "PyTorch_CPU_5Tile_ms": f"{cpu_m:.1f} ± {cpu_s:.1f}",
            "ONNX_CPU_5Tile_ms": f"{onnx_m:.1f} ± {onnx_s:.1f}" if np.isfinite(onnx_m) else "N/A",
            "ONNX_MB": round(onnx_mb, 2) if np.isfinite(onnx_mb) else np.nan,
        }
        hw_rows.append(row)
        print(
            f"  {label:22s} | M4 MPS={row['MPS_5Tile_ms']:14s} ms | "
            f"PyTorch CPU={row['PyTorch_CPU_5Tile_ms']:15s} ms | "
            f"ONNX CPU={row['ONNX_CPU_5Tile_ms']:15s} ms ({row['ONNX_MB']} MB)"
        )

    with open(OUT_DIR / "hardware_latency_profile.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=hw_rows[0].keys())
        w.writeheader()
        w.writerows(hw_rows)


def main():
    rng = np.random.default_rng(SEED)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = YOLO(str(WEIGHTS_1024))
    warmup_multiscale(model, STAGE3_CFG["imgsz"], device)

    with open(PATCHES_CSV, newline="") as f:
        patch_rows = list(csv.DictReader(f))

    print("=" * 124)
    print(f"STAGE 3: PRELOADING 15 HiRISE PATCHES + FROZEN STAGE 1 GT | MODEL=YOLO11s-seg (1024px) ON {device.upper()}")
    print("=" * 124)

    loaded_patches = {}
    patches_by_region = {}
    stage_timings = []

    for r in patch_rows:
        pid = r["Patch_ID"]
        region = r["Region"]
        patch = load_hirise_patch(region, int(r["DEM_Col"]), int(r["DEM_Row"]), int(r["Width_px"]), int(r["Height_px"]))
        gt = build_frozen_gt_layer(pid, patch, STAGE3_CFG)
        insts, infer_ms = extract_multiscale_instances(model, patch["opt_rgb"], patch["dx"], patch["dy"], STAGE3_CFG, device)
        maps = build_stage3_costmaps(patch, insts, STAGE3_CFG)

        loaded_patches[pid] = {"meta": r, "patch": patch, "gt": gt, "insts": insts, "maps": maps, "infer_ms": infer_ms}
        patches_by_region.setdefault(region, []).append(pid)
        stage_timings.append({
            "Patch_ID": pid, "Region": region,
            "GT_All": gt["n_gt_all"], "GT_Haz": gt["n_gt_haz"], "GT_Haz_Rover": gt["n_gt_haz_rover"],
            "Pred_All": maps["n_pred_total"], "Pred_Haz": maps["n_pred_haz"], "Pred_3D_Rejected": maps["n_pred_rej"],
            "DiskIO_ms": round(patch["io_ms"], 2), "YOLO_MS_ms": round(infer_ms, 2),
            "Slope_ms": round(maps["geo_ms"], 2), "Fusion_Az3D_ms": round(maps["fusion_ms"], 2),
        })
        print(
            f"  {pid:14s} | GT_Haz={gt['n_gt_haz']:2d} (Rov={gt['n_gt_haz_rover']:2d}) | "
            f"Pred_Haz={maps['n_pred_haz']:2d} (Rej={maps['n_pred_rej']:2d}) | "
            f"YOLO={infer_ms:5.1f}ms | Slope={maps['geo_ms']:4.1f}ms | AzFusion={maps['fusion_ms']:5.1f}ms"
        )

    with open(OUT_DIR / "stage3_timing_breakdown.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=stage_timings[0].keys())
        w.writeheader()
        w.writerows(stage_timings)

    # --------------------------------------------------------------------------
    # BENCHMARK 3A: 100 UNBIASED MULTI-REGION ROUTES (20 / REGION)
    # --------------------------------------------------------------------------
    bank_3a = []
    rc = 0
    for region, pids in sorted(patches_by_region.items()):
        quotas = [7, 7, 6]
        for pid, q in zip(pids, quotas):
            entry = loaded_patches[pid]
            rts = sample_gt_blind_routes(entry["patch"], entry["gt"], q, rng, require_gt_haz_chord=False)
            for rt in rts:
                rc += 1
                bank_3a.append((f"R{rc:03d}", pid, rt))

    rows_3a = execute_route_suite(bank_3a, loaded_patches, "Regional_100")
    with open(OUT_DIR / "benchmark_3a_regional100_raw.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows_3a[0].keys())
        w.writeheader()
        w.writerows(rows_3a)
    summarize_suite(rows_3a, "BENCHMARK 3A: UNBIASED MULTI-REGION ABLATION", "benchmark_3a_regional100")

    # Regional breakdown CSV for Benchmark 3A
    reg_rows = []
    for region in sorted(patches_by_region.keys()):
        for p in PLANNER_ORDER:
            sub = [r for r in rows_3a if r["Region"] == region and r["Planner"] == p]
            found = [r for r in sub if r["Path_Found"]]
            n = max(len(sub), 1)
            reg_rows.append({
                "Region": region, "Planner": p, "N": n,
                "Path_Found_%": round(100.0 * len(found) / n, 1),
                "Safe_Success_%": round(100.0 * sum(1 for r in sub if r["Safe_Success"]) / n, 1),
                "Tipping_Col_%": round(100.0 * sum(1 for r in sub if r["Tipping_Col"]) / n, 1),
                "GT_Crater_Intr_%": round(100.0 * sum(1 for r in sub if r["GT_Crater_Intr_Flag"]) / n, 1),
                "Detour_Mean": round(float(np.mean([r["Detour_Pct"] for r in found])), 2) if found else np.nan,
                "MaxSlope_Mean": round(float(np.mean([r["Max_Slope_deg"] for r in found])), 2) if found else np.nan,
            })
    with open(OUT_DIR / "benchmark_3a_by_region.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=reg_rows[0].keys())
        w.writeheader()
        w.writerows(reg_rows)

    # --------------------------------------------------------------------------
    # BENCHMARK 3B: 50 TARGETED CRATER-FIELD STRESS ROUTES (CHORD HITS GT HAZ CRATER)
    # --------------------------------------------------------------------------
    crater_rich_pids = [pid for pid, e in loaded_patches.items() if e["gt"]["n_gt_haz_rover"] >= 1]
    crater_rich_pids.sort(key=lambda p: loaded_patches[p]["gt"]["n_gt_haz_rover"], reverse=True)
    # Allocate 50 routes proportionally across patches with rover-scale GT hazardous craters
    tot_c = sum(loaded_patches[p]["gt"]["n_gt_haz_rover"] for p in crater_rich_pids)
    quotas_b = {p: max(3, int(round(50 * loaded_patches[p]["gt"]["n_gt_haz_rover"] / tot_c))) for p in crater_rich_pids}
    # Normalize sum to exact 50
    while sum(quotas_b.values()) > 50:
        p_max = max(quotas_b, key=lambda k: quotas_b[k])
        quotas_b[p_max] -= 1
    while sum(quotas_b.values()) < 50:
        quotas_b[crater_rich_pids[0]] += 1

    bank_3b = []
    sc = 0
    print("\n--- Sampling Benchmark 3B (Targeted Crater-Field Stress Routes) ---")
    for pid in crater_rich_pids:
        entry = loaded_patches[pid]
        rts = sample_gt_blind_routes(
            entry["patch"], entry["gt"], quotas_b[pid], rng,
            require_gt_haz_chord=True, min_dist_m=220.0, max_dist_m=850.0
        )
        print(f"  {pid:14s} (GT Rover Haz={entry['gt']['n_gt_haz_rover']:2d}) -> sampled {len(rts):2d} crater-intersecting routes")
        for rt in rts:
            sc += 1
            bank_3b.append((f"S{sc:03d}", pid, rt))

    rows_3b = execute_route_suite(bank_3b, loaded_patches, "CraterStress_50")
    with open(OUT_DIR / "benchmark_3b_crater_stress_raw.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows_3b[0].keys())
        w.writeheader()
        w.writerows(rows_3b)
    summarize_suite(rows_3b, "BENCHMARK 3B: TARGETED CRATER-FIELD STRESS TEST", "benchmark_3b_crater_stress")

    # --------------------------------------------------------------------------
    # BENCHMARK 3C: FIXED-GT HYPERPARAMETER SENSITIVITY SWEEPS (30 MIXED ROUTES)
    # --------------------------------------------------------------------------
    print("\n" + "=" * 124)
    print("BENCHMARK 3C: FIXED-GT SENSITIVITY SWEEPS (15 REGIONAL + 15 CRATER-STRESS = 30 ROUTES, DECOUPLED METRICS)")
    print("=" * 124)

    sweep_bank = []
    reg_seen = {}
    for item in bank_3a:
        reg = loaded_patches[item[1]]["meta"]["Region"]
        if reg_seen.get(reg, 0) < 3:
            sweep_bank.append(item)
            reg_seen[reg] = reg_seen.get(reg, 0) + 1
    sweep_bank.extend(bank_3b[:15])

    sweeps = [
        ("conf",       [0.08, 0.15, 0.25, 0.40]),
        ("penalty_P",  [1.0, 2.0, 3.5, 5.0, 10.0]),
        ("downsample", [1, 2, 4, 8]),
        ("sigma_m",    [1.0, 2.0, 3.0, 5.0]),
    ]
    sens_rows = []

    for param, values in sweeps:
        print(f"\n  Sweeping {param}: {values}")
        for val in values:
            cfg_s = copy.deepcopy(STAGE3_CFG)
            cfg_s[param] = val
            patch_cache = {}
            found_f, tip_f, intr_f, safe_f = [], [], [], []
            intr_ms, detours, maxslps, astars = [], [], [], []

            for rid, pid, rt in sweep_bank:
                entry = loaded_patches[pid]
                patch, gt = entry["patch"], entry["gt"]  # FROZEN Stage 1 GT!
                if pid not in patch_cache:
                    if param == "conf":
                        insts_s, _ = extract_multiscale_instances(model, patch["opt_rgb"], patch["dx"], patch["dy"], cfg_s, device)
                        maps_s = build_stage3_costmaps(patch, insts_s, cfg_s)
                    elif param == "sigma_m":
                        maps_s = build_stage3_costmaps(patch, entry["insts"], cfg_s)
                    else:
                        maps_s = entry["maps"]
                    patch_cache[pid] = maps_s

                maps_s = patch_cache[pid]
                pc, pl = maps_s["planners"]["Proposed_MultiModal"]
                path, a_ms, _, _ = plan_route(pc, pl, rt["start_rc"], rt["goal_rc"], cfg_s)
                astars.append(a_ms)

                if path is None:
                    found_f.append(False); tip_f.append(False); intr_f.append(False); safe_f.append(False)
                else:
                    m = evaluate_against_frozen_gt(path, patch, gt, rt["start_rc"], rt["goal_rc"])
                    c_in = m["gt_haz_intr_m"] > 0.0
                    found_f.append(True)
                    tip_f.append(m["tipping_col"])
                    intr_f.append(c_in)
                    safe_f.append((not m["tipping_col"]) and (not c_in))
                    intr_ms.append(m["gt_haz_intr_m"])
                    detours.append(m["detour_pct"])
                    maxslps.append(m["max_slope_deg"])

            row = {
                "Parameter": param, "Value": val, "N_Routes": len(sweep_bank),
                "Path_Found_%": round(100.0 * np.mean(found_f), 1),
                "Safe_Success_%": round(100.0 * np.mean(safe_f), 1),
                "Tipping_Col_%": round(100.0 * np.mean(tip_f), 1),
                "GT_Crater_Intr_%": round(100.0 * np.mean(intr_f), 1),
                "GT_Crater_Intr_m": round(float(np.mean(intr_ms)), 2) if intr_ms else np.nan,
                "Detour_Pct_Mean": round(float(np.mean(detours)), 2) if detours else np.nan,
                "MaxSlope_deg_Mean": round(float(np.mean(maxslps)), 2) if maxslps else np.nan,
                "AStar_ms_Mean": round(float(np.mean(astars)), 2),
            }
            sens_rows.append(row)
            print(
                f"    {param}={str(val):4s} | Found={row['Path_Found_%']:5.1f}% | Safe={row['Safe_Success_%']:5.1f}% | "
                f"TipCol={row['Tipping_Col_%']:4.1f}% | GT_CratIn={row['GT_Crater_Intr_%']:4.1f}% ({row['GT_Crater_Intr_m']:5.2f}m) | "
                f"Detour={row['Detour_Pct_Mean']:5.2f}% | MaxSlp={row['MaxSlope_deg_Mean']:4.1f}° | A*={row['AStar_ms_Mean']:5.1f}ms"
            )

    with open(OUT_DIR / "benchmark_3c_sensitivity_fixed_gt.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sens_rows[0].keys())
        w.writeheader()
        w.writerows(sens_rows)

    # Stage 3D: Honest hardware compute profiling
    profile_hardware_backends(loaded_patches["Oxia_P2"]["patch"])

    print("\n" + "=" * 124)
    print(f"STAGE 3 COMPLETE! All non-circular benchmark CSVs saved to: {OUT_DIR}")
    print("=" * 124)


if __name__ == "__main__":
    main()
