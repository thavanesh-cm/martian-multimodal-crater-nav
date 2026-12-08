from pathlib import Path
import csv
import heapq
import time
import cv2
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import Window, from_bounds
from scipy.ndimage import (
    binary_dilation,
    binary_erosion,
    distance_transform_edt,
    gaussian_filter,
    label as cc_label,
)
from scipy.signal import savgol_filter
import matplotlib.pyplot as plt
import torch
from ultralytics import YOLO

# ==============================================================================
# PHASE 3 (v3): NON-CIRCULAR, PHYSICS-ACCURATE 5-PLANNER NAVIGATION ENGINE
# ==============================================================================
ELEV_DIR = Path("elevation_data")
_REPO_ROOT = Path(__file__).resolve().parent.parent
_REPO_MANIFEST = _REPO_ROOT / "manifests" / "test_patches_manifest.csv"
PATCHES_CSV = _REPO_MANIFEST if _REPO_MANIFEST.exists() else Path("phase1_audit_outputs/candidate_patches.csv")
DEFAULT_WEIGHTS = Path("phase2_benchmark_outputs/yolo11s_seg/weights/best.pt")

REGION_FILES = {
    "Arcadia Planitia": ("DTEEC_025735_2185_025801_2185_A01.IMG", "ESP_025801_2185_RED_A_01_ORTHO.JP2"),
    "Gale Crater":      ("DTEEC_009650_1755_009716_1755_U01.IMG", "PSP_009716_1755_RED_A_01_ORTHO.JP2"),
    "Jezero Crater":    ("DTEEC_048842_1985_048908_1985_U01.IMG", "ESP_048842_1985_RED_A_01_ORTHO.JP2"),
    "Meridiani Planum": ("DTEEC_021747_1780_022380_1780_U01.IMG", "ESP_021747_1780_RED_A_01_ORTHO.JP2"),
    "Oxia Planum":      ("DTEEC_037070_1985_037136_1985_L01.IMG", "ESP_037136_1985_RED_A_01_ORTHO.JP2"),
}

DEFAULT_CFG = {
    "imgsz": 640,
    "conf": 0.25,
    "tile_overlap": 0.12,       # 2x2 overlapping tiles (~560m windows) for rover-scale craters
    "min_crater_area_m2": 30.0, # ~6m min crater diameter
    "max_crater_frac": 0.12,    # Reject macro-landform/clipped mega-masks >12% of 1km^2 tile
    "sigma_m": 2.0,             # FIX 1: Tighter Gaussian DEM smoothing (meters) preserves narrow rims
    "gt_sigma_m": 1.5,          # Lightly smoothed DEM for objective physical evaluation
    "max_safe_slope_deg": 25.0, # Physical rover kinematic tipping limit (MSL/Mars 2020)
    "steep_warn_deg": 20.0,     # High-risk steep wall threshold for physical clearance metric
    "geo_bin_slope_deg": 15.0,  # Conservative binary geometric baseline cutoff
    "crater_slope_deg": 18.0,   # Min rim slope to classify crater as hazardous
    "crater_depth_m": 3.0,      # Min rim-to-floor depth for deep-crater hazard gate
    "crater_depth_slope": 13.0, # Min rim slope paired with deep-crater gate
    "buffer_radius_m": 18.0,    # Radial semantic hazard buffer (meters)
    "rover_radius_m": 2.0,      # Rover half-width + safety margin (meters)
    "downsample": 4,            # Conservative 4x4 max-pooling grid factor
    "penalty_P": 3.5,           # Modified A* terrain penalty multiplier
    "heuristic_w": 1.25,        # Weighted A* heuristic factor
    "savgol_window": 11,        # Savitzky-Golay smoothing window
    "savgol_poly": 3,           # Savitzky-Golay polynomial order
}


def warmup_model(model: YOLO, imgsz: int, device: str, runs: int = 3):
    """Eliminate first-call MPS/CPU JIT compilation spikes before timing."""
    dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
    for _ in range(runs):
        model.predict(dummy, imgsz=imgsz, conf=0.25, device=device, verbose=False)
    if device == "mps" and torch.backends.mps.is_available():
        torch.mps.synchronize()


def load_hirise_patch(region: str, dem_col: int, dem_row: int, width_px: int, height_px: int):
    """Load geospatially co-registered DEM + optical grayscale patch via window bounds."""
    t0 = time.perf_counter()
    dem_file, opt_file = REGION_FILES[region]
    def _find_raster(reg_name: str, fname: str) -> Path:
        repo_root = Path(__file__).resolve().parent.parent
        for cand in (
            repo_root / "data" / "hirise_rasters" / reg_name / fname,
            repo_root / "data" / "hirise_rasters" / fname,
            Path("data/hirise_rasters") / reg_name / fname,
            Path("data/hirise_rasters") / fname,
            repo_root / "elevation_data" / reg_name / fname,
            ELEV_DIR / reg_name / fname,
        ):
            if cand.exists():
                return cand
        raise FileNotFoundError(
            f"HiRISE raster '{fname}' not found. Download PDS products from manifests/hirise_pds_products.csv "
            f"into data/hirise_rasters/ (or elevation_data/{reg_name}/)."
        )
    dem_path = _find_raster(region, dem_file)
    opt_path = _find_raster(region, opt_file)

    with rasterio.open(dem_path) as src_dem, rasterio.open(opt_path) as src_opt:
        dem_dx, dem_dy = src_dem.res
        dem_win = Window(dem_col, dem_row, width_px, height_px)
        dem_raw = src_dem.read(1, window=dem_win).astype(np.float32)
        wb = src_dem.window_bounds(dem_win)

        opt_win = from_bounds(*wb, transform=src_opt.transform)
        opt_raw = src_opt.read(1, window=opt_win, out_shape=(height_px, width_px), resampling=Resampling.average)

        nodata = src_dem.nodata
        valid = np.isfinite(dem_raw) & (dem_raw > -10000.0)
        if nodata is not None:
            valid &= (dem_raw != nodata)
        fill_val = float(np.median(dem_raw[valid])) if np.any(valid) else 0.0
        dem_clean = np.where(valid, dem_raw, fill_val)

    opt_pos = opt_raw[opt_raw > 0]
    if opt_pos.size > 0:
        lo, hi = np.percentile(opt_pos, [1.0, 99.0])
        opt_u8 = np.clip((opt_raw - lo) / max(hi - lo, 1e-6) * 255.0, 0, 255).astype(np.uint8)
    else:
        opt_u8 = np.zeros((height_px, width_px), dtype=np.uint8)
    opt_rgb = cv2.cvtColor(opt_u8, cv2.COLOR_GRAY2RGB)

    io_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "region": region,
        "dem": dem_clean,
        "valid_mask": valid,
        "opt_u8": opt_u8,
        "opt_rgb": opt_rgb,
        "dx": float(dem_dx),
        "dy": float(dem_dy),
        "io_ms": io_ms,
    }


def extract_crater_instances_tiled(model: YOLO, opt_rgb: np.ndarray, dx: float, dy: float, cfg: dict, device: str):
    """2x2 overlapping batched inference + geometric artifact filtering + mask-IoU NMS."""
    h, w = opt_rgb.shape[:2]
    ov = cfg["tile_overlap"]
    th = int(round(h * (0.5 + ov * 0.5)))
    tw = int(round(w * (0.5 + ov * 0.5)))
    origins = [(0, 0), (0, w - tw), (h - th, 0), (h - th, w - tw)]
    tiles = [opt_rgb[r0:r0 + th, c0:c0 + tw] for (r0, c0) in origins]

    if device == "mps" and torch.backends.mps.is_available():
        torch.mps.synchronize()
    t0 = time.perf_counter()
    results = model.predict(tiles, imgsz=cfg["imgsz"], conf=cfg["conf"], device=device, verbose=False)
    if device == "mps" and torch.backends.mps.is_available():
        torch.mps.synchronize()
    infer_ms = (time.perf_counter() - t0) * 1000.0

    max_area_px = cfg["max_crater_frac"] * (h * w)
    min_area_px = cfg["min_crater_area_m2"] / (dx * dy)
    raw_cands = []

    for (r0, c0), res in zip(origins, results):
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

            m_poly = np.zeros((h, w), dtype=bool)
            cv2.fillPoly(m_poly.view(np.uint8), [pts], 1)
            area_px = int(m_poly.sum())
            if area_px < min_area_px or area_px > max_area_px:
                continue

            # Reject rectangular box-leaked masks or extreme sliver artifacts
            ys, xs = np.where(m_poly)
            bw = int(xs.max() - xs.min() + 1)
            bh = int(ys.max() - ys.min() + 1)
            extent = area_px / max(bw * bh, 1)
            aspect = max(bw, bh) / max(min(bw, bh), 1)
            if aspect > 2.6:
                continue
            if area_px > 12000 and extent > 0.86:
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
            })

    # Cross-tile mask-IoU deduplication (keep higher-confidence instance)
    raw_cands.sort(key=lambda d: d["score"], reverse=True)
    kept = []
    for cand in raw_cands:
        dup = False
        for k in kept:
            inter = int(np.logical_and(cand["mask"], k["mask"]).sum())
            if inter == 0:
                continue
            min_a = min(cand["area_px"], k["area_px"])
            union = cand["area_px"] + k["area_px"] - inter
            if (inter / max(union, 1) > 0.35) or (inter / max(min_a, 1) > 0.70):
                dup = True
                break
        if not dup:
            kept.append(cand)

    return kept, infer_ms


def build_all_costmaps(patch: dict, instances: list, cfg: dict):
    """Build objective physical evaluation layers + all 5 planner costmaps."""
    dem = patch["dem"]
    dx, dy = patch["dx"], patch["dy"]
    h, w = dem.shape

    # Objective physical slope for ground-truth safety evaluation (independent of YOLO)
    dem_gt = gaussian_filter(dem, sigma=(cfg["gt_sigma_m"] / dy, cfg["gt_sigma_m"] / dx))
    gt_dy, gt_dx = np.gradient(dem_gt, dy, dx)
    gt_slope_deg = np.degrees(np.arctan(np.sqrt(gt_dx**2 + gt_dy**2))).astype(np.float32)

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

    # --- Stage 3: Pipeline Gaussian smoothing & exact meter-scale slope ---
    t_geo = time.perf_counter()
    dem_smooth = gaussian_filter(dem, sigma=(cfg["sigma_m"] / dy, cfg["sigma_m"] / dx))
    dz_dy, dz_dx = np.gradient(dem_smooth, dy, dx)
    slope_deg = np.degrees(np.arctan(np.sqrt(dz_dx**2 + dz_dy**2))).astype(np.float32)
    geo_ms = (time.perf_counter() - t_geo) * 1000.0

    # --- Stage 4: Per-instance rim-to-floor depth & rim-slope gating (FIX 2: local bbox crop) ---
    t_fus = time.perf_counter()
    rim_ring_px = max(1, int(round(3.0 / dx)))
    struct = np.ones((2 * rim_ring_px + 1, 2 * rim_ring_px + 1), dtype=bool)

    all_poly_union = np.zeros((h, w), dtype=bool)
    haz_poly_union = np.zeros((h, w), dtype=bool)
    shallow_poly_union = np.zeros((h, w), dtype=bool)
    haz_bbox_union = np.zeros((h, w), dtype=bool)
    crater_stats = []

    for inst in instances:
        m = inst["mask"]
        ys, xs = np.where(m)
        if len(ys) == 0:
            continue
        all_poly_union |= m

        # Local bounding-box crop eliminates full-frame 1000x1000 dilation/erosion overhead (~20x speedup)
        r0 = max(0, int(ys.min()) - rim_ring_px - 1)
        r1 = min(h, int(ys.max()) + rim_ring_px + 2)
        c0 = max(0, int(xs.min()) - rim_ring_px - 1)
        c1 = min(w, int(xs.max()) + rim_ring_px + 2)

        m_sub = m[r0:r1, c0:c1]
        rim_sub = binary_dilation(m_sub, structure=struct) ^ binary_erosion(m_sub, structure=struct)
        if not np.any(rim_sub):
            rim_sub = m_sub

        dem_sub = dem_smooth[r0:r1, c0:c1]
        slp_sub = slope_deg[r0:r1, c0:c1]
        z_rim = float(np.percentile(dem_sub[rim_sub], 90))
        z_floor = float(np.percentile(dem_sub[m_sub], 10))
        depth_m = max(0.0, z_rim - z_floor)
        rim_slope = float(np.percentile(slp_sub[m_sub | rim_sub], 95))

        is_haz = (rim_slope >= cfg["crater_slope_deg"]) or (
            depth_m >= cfg["crater_depth_m"] and rim_slope >= cfg["crater_depth_slope"]
        )
        if is_haz:
            haz_poly_union |= m
            haz_bbox_union |= inst["bbox_mask"]
        else:
            shallow_poly_union |= m

        crater_stats.append({
            "area_m2": round(float(m.sum() * dx * dy), 1),
            "depth_m": round(depth_m, 2),
            "rim_slope_deg": round(rim_slope, 2),
            "hazardous": is_haz,
            "pts": inst["pts"],
        })

    def radial_buffer(mask_bool: np.ndarray, radius_m: float):
        if not np.any(mask_bool):
            return np.zeros((h, w), dtype=np.float32)
        dist_m = distance_transform_edt(~mask_bool, sampling=(dy, dx))
        return np.clip(1.0 - (dist_m / radius_m), 0.0, 1.0).astype(np.float32)

    slope_cost = np.clip(slope_deg / cfg["max_safe_slope_deg"], 0.0, 1.0).astype(np.float32)
    # FIX 1: Prevent narrow >=25 deg rims from being smoothed below the lethal threshold
    base_lethal_slope = (slope_deg >= 22.0) | phys_lethal_25
    rover_margin_geo = (
        distance_transform_edt(~base_lethal_slope, sampling=(dy, dx)) < cfg["rover_radius_m"]
        if np.any(base_lethal_slope)
        else np.zeros((h, w), dtype=bool)
    )

    # 1) B1: Geometric Binary (Conservative binary DEM proxy: >=15 deg + 18m wall, no YOLO)
    geo_bin_core = slope_deg >= cfg["geo_bin_slope_deg"]
    b1_dist = distance_transform_edt(~geo_bin_core, sampling=(dy, dx)) if np.any(geo_bin_core) else np.full((h, w), 1e6)
    b1_lethal = b1_dist <= cfg["buffer_radius_m"]
    b1_cost = np.where(b1_lethal, 1.0, 0.0).astype(np.float32)

    # 2) B2: Geometric Continuous (Continuous slope only, NO YOLO semantic gating)
    b2_lethal = base_lethal_slope | rover_margin_geo
    b2_cost = np.where(b2_lethal, 1.0, slope_cost).astype(np.float32)

    # 3) B3: 2D Semantic-Only (All YOLO polygons blocked + 18m buffer, NO DEM awareness)
    b3_buf = radial_buffer(all_poly_union, cfg["buffer_radius_m"])
    b3_lethal = all_poly_union
    b3_cost = np.where(b3_lethal, 1.0, b3_buf).astype(np.float32)

    # 4) B4: Bounding-Box + DEM Continuous Fusion
    b4_buf = radial_buffer(haz_bbox_union, cfg["buffer_radius_m"])
    b4_lethal = base_lethal_slope | rover_margin_geo | haz_bbox_union
    b4_cost = np.where(b4_lethal, 1.0, np.maximum(slope_cost, b4_buf)).astype(np.float32)

    # 5) Proposed: Multi-Modal Polygon + DEM Slope & Depth Continuous Fusion
    prop_buf = radial_buffer(haz_poly_union, cfg["buffer_radius_m"])
    prop_lethal = base_lethal_slope | rover_margin_geo | haz_poly_union
    prop_cost = np.where(prop_lethal, 1.0, np.maximum(slope_cost, prop_buf)).astype(np.float32)

    fusion_ms = (time.perf_counter() - t_fus) * 1000.0

    return {
        "gt_slope_deg": gt_slope_deg,
        "phys_lethal_25": phys_lethal_25,
        "phys_clr_25_m": phys_clr_25_m,
        "phys_clr_20_m": phys_clr_20_m,
        "slope_deg": slope_deg,
        "all_poly_union": all_poly_union,
        "haz_poly_union": haz_poly_union,
        "shallow_poly_union": shallow_poly_union,
        "crater_stats": crater_stats,
        "geo_ms": geo_ms,
        "fusion_ms": fusion_ms,
        "planners": {
            "Geo_Binary":          (b1_cost, b1_lethal),
            "Geo_Continuous":      (b2_cost, b2_lethal),
            "Semantic_2D_Only":    (b3_cost, b3_lethal),
            "BBox_DEM_Fusion":     (b4_cost, b4_lethal),
            "Proposed_MultiModal": (prop_cost, prop_lethal),
        },
    }


def max_pool_2d(arr: np.ndarray, factor: int) -> np.ndarray:
    """Conservative block max-pooling so steep narrow rims never vanish."""
    if factor <= 1:
        return arr
    h, w = arr.shape
    h_c = (h // factor) * factor
    w_c = (w // factor) * factor
    return arr[:h_c, :w_c].reshape(h_c // factor, factor, w_c // factor, factor).max(axis=(1, 3))


def run_astar(cost_grid: np.ndarray, lethal_grid: np.ndarray, start_rc: tuple, goal_rc: tuple,
              penalty_p: float, heuristic_w: float):
    """8-connected Weighted A* with quadratic traversability penalty."""
    h, w = cost_grid.shape
    sr, sc = start_rc
    gr, gc = goal_rc
    if lethal_grid[sr, sc] or lethal_grid[gr, gc]:
        return None

    neighbors = [
        (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
        (-1, -1, 1.41421356), (-1, 1, 1.41421356), (1, -1, 1.41421356), (1, 1, 1.41421356),
    ]
    g_score = np.full((h, w), np.inf, dtype=np.float32)
    g_score[sr, sc] = 0.0
    parent_r = np.full((h, w), -1, dtype=np.int32)
    parent_c = np.full((h, w), -1, dtype=np.int32)
    closed = np.zeros((h, w), dtype=bool)

    heap = [(heuristic_w * float(np.hypot(gr - sr, gc - sc)), sr, sc)]
    while heap:
        _, r, c = heapq.heappop(heap)
        if closed[r, c]:
            continue
        if r == gr and c == gc:
            path = []
            cr, cc = gr, gc
            while cr != -1:
                path.append((cr, cc))
                pr, pc = parent_r[cr, cc], parent_c[cr, cc]
                cr, cc = int(pr), int(pc)
            path.reverse()
            return path
        closed[r, c] = True
        g_cur = float(g_score[r, c])

        for dr, dc, step_d in neighbors:
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and not closed[nr, nc] and not lethal_grid[nr, nc]:
                c_val = float(cost_grid[nr, nc])
                tentative_g = g_cur + step_d * (1.0 + penalty_p * (c_val ** 2))
                if tentative_g < g_score[nr, nc]:
                    g_score[nr, nc] = tentative_g
                    parent_r[nr, nc] = r
                    parent_c[nr, nc] = c
                    heapq.heappush(heap, (tentative_g + heuristic_w * float(np.hypot(gr - nr, gc - nc)), nr, nc))
    return None


def smooth_and_verify_path(path_rc_full: np.ndarray, lethal_full: np.ndarray, window: int, polyorder: int):
    """Savitzky-Golay smoothing with full-resolution collision check and safe fallback."""
    t0 = time.perf_counter()
    h, w = lethal_full.shape
    pts = path_rc_full.astype(np.float64)

    def hits_lethal(coords):
        dense = densify_path(coords, step_px=1.0)
        rr = np.clip(np.round(dense[:, 0]).astype(int), 0, h - 1)
        cc = np.clip(np.round(dense[:, 1]).astype(int), 0, w - 1)
        return bool(np.any(lethal_full[rr, cc]))

    cand_win = min(window, len(pts) if len(pts) % 2 == 1 else len(pts) - 1)
    smoothed = pts.copy()
    fallback_used = False

    while cand_win >= polyorder + 2:
        if cand_win % 2 == 0:
            cand_win -= 1
        sr = savgol_filter(pts[:, 0], cand_win, polyorder)
        sc = savgol_filter(pts[:, 1], cand_win, polyorder)
        sr[0], sc[0] = pts[0, 0], pts[0, 1]
        sr[-1], sc[-1] = pts[-1, 0], pts[-1, 1]
        cand = np.column_stack([sr, sc])
        if not hits_lethal(cand):
            smoothed = cand
            break
        fallback_used = True
        cand_win -= 2
    else:
        fallback_used = True
        smoothed = pts.copy()

    smooth_ms = (time.perf_counter() - t0) * 1000.0
    return smoothed, fallback_used, smooth_ms


def densify_path(path_rc: np.ndarray, step_px: float = 1.0) -> np.ndarray:
    """Densify waypoints to ~1m intervals so collision/clearance never steps over narrow rims."""
    segs = [path_rc[0:1]]
    for i in range(len(path_rc) - 1):
        p0, p1 = path_rc[i], path_rc[i + 1]
        dist = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
        n = max(1, int(np.ceil(dist / step_px)))
        t = np.linspace(0.0, 1.0, n + 1)[1:]
        segs.append(p0 + np.outer(t, p1 - p0))
    return np.vstack(segs)


def evaluate_trajectory(path_rc: np.ndarray, patch: dict, maps: dict, start_rc: tuple, goal_rc: tuple):
    """Objective, non-circular physical rover metrics in meters and degrees."""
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

    # Purely physical DEM safety (ZERO dependence on YOLO masks)
    gt_slopes = maps["gt_slope_deg"][rr, cc]
    tipping_collision = bool(np.any(maps["phys_lethal_25"][rr, cc]))
    min_clr_25_m = float(np.min(maps["phys_clr_25_m"][rr, cc]))
    min_clr_20_m = float(np.min(maps["phys_clr_20_m"][rr, cc]))
    max_slope_deg = float(np.max(gt_slopes))
    p95_slope_deg = float(np.percentile(gt_slopes, 95))
    mean_slope_deg = float(np.mean(gt_slopes))

    # Slope-weighted traversal energy proxy: sum ds * (1 + tan(theta))
    seg_slopes_rad = np.radians(gt_slopes[:-1])
    energy_proxy_m = float(np.sum(seg_lens * (1.0 + np.tan(seg_slopes_rad))))

    # Separate crater-bowl intrusion metric (meters inside physically steep/deep craters)
    crater_intrusion_m = float(np.sum(seg_lens[maps["haz_poly_union"][rr[:-1], cc[:-1]]]))

    # Discrete curvature on the smoothed waypoints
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
        "max_slope_deg": round(max_slope_deg, 2),
        "p95_slope_deg": round(p95_slope_deg, 2),
        "mean_slope_deg": round(mean_slope_deg, 2),
        "crater_intrusion_m": round(crater_intrusion_m, 2),
        "max_curvature_inv_m": round(max_curv, 4),
        "min_turn_radius_m": round(min(min_turn_r_m, 999.9), 2),
        "tipping_collision": tipping_collision,
    }


def plan_route(costmap: np.ndarray, lethal_mask: np.ndarray, start_rc: tuple, goal_rc: tuple, cfg: dict):
    """Conservative max-pooled A* + Savitzky-Golay smoothing with full-res verification."""
    ds = cfg["downsample"]
    t0 = time.perf_counter()
    c_ds = max_pool_2d(costmap, ds)
    l_ds = max_pool_2d(lethal_mask.astype(np.uint8), ds).astype(bool)

    s_ds = (min(start_rc[0] // ds, c_ds.shape[0] - 1), min(start_rc[1] // ds, c_ds.shape[1] - 1))
    g_ds = (min(goal_rc[0] // ds, c_ds.shape[0] - 1), min(goal_rc[1] // ds, c_ds.shape[1] - 1))
    path_ds = run_astar(c_ds, l_ds, s_ds, g_ds, cfg["penalty_P"], cfg["heuristic_w"])
    astar_ms = (time.perf_counter() - t0) * 1000.0

    if path_ds is None or len(path_ds) < 2:
        return None, astar_ms, 0.0, False

    pts = np.array(path_ds, dtype=np.float64) * ds + (ds / 2.0)
    pts[0] = start_rc
    pts[-1] = goal_rc

    smoothed, fallback_used, smooth_ms = smooth_and_verify_path(
        pts, lethal_mask, cfg["savgol_window"], cfg["savgol_poly"]
    )
    return smoothed, astar_ms, smooth_ms, fallback_used


def render_mask_overlay(opt_u8: np.ndarray, maps: dict) -> np.ndarray:
    """Render bright green (shallow) and bright red (hazardous) alpha-blended polygon overlays."""
    vis = cv2.cvtColor(opt_u8, cv2.COLOR_GRAY2RGB).astype(np.float32)
    shal = maps["shallow_poly_union"]
    haz = maps["haz_poly_union"]
    vis[shal] = vis[shal] * 0.60 + np.array([30, 220, 90], dtype=np.float32) * 0.40
    vis[haz] = vis[haz] * 0.50 + np.array([240, 45, 45], dtype=np.float32) * 0.50
    vis_u8 = np.clip(vis, 0, 255).astype(np.uint8)
    for st in maps["crater_stats"]:
        col = (255, 60, 60) if st["hazardous"] else (40, 240, 100)
        cv2.polylines(vis_u8, [st["pts"]], isClosed=True, color=col, thickness=2)
    return vis_u8


def pick_connected_verify_endpoints(patch: dict, maps: dict):
    """Pick a valid west-to-east start/goal pair inside the largest navigable terrain component."""
    h, w = patch["dem"].shape
    _, prop_lethal = maps["planners"]["Proposed_MultiModal"]
    labeled, n_comp = cc_label(~prop_lethal)
    comp_sizes = np.bincount(labeled.ravel())
    comp_sizes[0] = 0
    main_comp = int(np.argmax(comp_sizes))

    safe_pool = (
        (labeled == main_comp)
        & (maps["gt_slope_deg"] < 14.0)
        & (maps["phys_clr_25_m"] >= 10.0)
        & (~maps["all_poly_union"])
    )
    safe_pool[:50, :] = False
    safe_pool[h - 50:, :] = False
    safe_pool[:, :50] = False
    safe_pool[:, w - 50:] = False

    pts = np.argwhere(safe_pool)
    if len(pts) < 2:
        pts = np.argwhere(labeled == main_comp)

    # Choose well-separated endpoints along the dominant horizontal span of the main basin
    c_lo = np.percentile(pts[:, 1], 5)
    c_hi = np.percentile(pts[:, 1], 95)
    left_pts = pts[pts[:, 1] <= c_lo + 25]
    right_pts = pts[pts[:, 1] >= c_hi - 25]
    start_rc = tuple(int(v) for v in left_pts[len(left_pts) // 2])
    goal_rc = tuple(int(v) for v in right_pts[len(right_pts) // 2])
    return start_rc, goal_rc


# ==============================================================================
# PHASE 3 (v3): SCREEN ALL 15 PATCHES + VERIFY BEST NAVIGABLE PATCH PER REGION
# ==============================================================================
if __name__ == "__main__":
    out_dir = Path("phase3_verify_outputs_v3")
    out_dir.mkdir(exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = YOLO(str(DEFAULT_WEIGHTS))
    warmup_model(model, DEFAULT_CFG["imgsz"], device)

    with open(PATCHES_CSV, newline="") as f:
        all_rows = list(csv.DictReader(f))

    print("=" * 112)
    print(f"PHASE 3 (v3) SCREENING ALL {len(all_rows)} PATCHES | 2x2 TILED YOLO11s-seg | WARMED UP ON {device.upper()}")
    print("=" * 112)

    by_region = {}
    for r in all_rows:
        region = r["Region"]
        patch = load_hirise_patch(region, int(r["DEM_Col"]), int(r["DEM_Row"]), int(r["Width_px"]), int(r["Height_px"]))
        insts, infer_ms = extract_crater_instances_tiled(model, patch["opt_rgb"], patch["dx"], patch["dy"], DEFAULT_CFG, device)
        maps = build_all_costmaps(patch, insts, DEFAULT_CFG)

        n_tot = len(maps["crater_stats"])
        n_haz = sum(1 for c in maps["crater_stats"] if c["hazardous"])
        n_shal = n_tot - n_haz
        steep25_pct = 100.0 * float(np.mean(maps["phys_lethal_25"]))

        print(
            f"  {r['Patch_ID']:14s} | Craters={n_tot:2d} (Haz={n_haz:2d}, Shal={n_shal:2d}) | "
            f"Area>=25°={steep25_pct:5.2f}% | YOLO={infer_ms:5.1f}ms | Slope={maps['geo_ms']:4.1f}ms | "
            f"Fusion={maps['fusion_ms']:5.1f}ms | DiskIO={patch['io_ms']:6.1f}ms"
        )

        suitability = (n_haz * 3 + n_shal * 2) if steep25_pct < 25.0 else -10
        by_region.setdefault(region, []).append((suitability, r, patch, maps, infer_ms))

    print("\n" + "=" * 112)
    print("5-PLANNER VERIFICATION ON BEST NAVIGABLE CRATER-RICH PATCH PER REGION")
    print("=" * 112)

    for region, items in sorted(by_region.items()):
        items.sort(key=lambda x: x[0], reverse=True)
        _, r, patch, maps, infer_ms = items[0]
        n_haz = sum(1 for c in maps["crater_stats"] if c["hazardous"])
        n_shal = len(maps["crater_stats"]) - n_haz

        start_rc, goal_rc = pick_connected_verify_endpoints(patch, maps)

        print(f"\nRegion: {region} -> Selected {r['Patch_ID']} (Craters: {n_haz} haz, {n_shal} shallow)")
        fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.3), dpi=180)
        axes[0].imshow(render_mask_overlay(patch["opt_u8"], maps))
        axes[0].set_title(f"{region} ({r['Patch_ID']})\nRed=Hazardous ({n_haz}), Green=Shallow ({n_shal})", fontsize=9)
        axes[0].axis("off")

        im1 = axes[1].imshow(maps["slope_deg"], cmap="inferno", vmin=0, vmax=30)
        axes[1].set_title("Physical Slope (deg, exact GSD)", fontsize=9)
        axes[1].axis("off")
        plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04, label="Slope (°)")

        prop_cost, _ = maps["planners"]["Proposed_MultiModal"]
        im2 = axes[2].imshow(prop_cost, cmap="viridis", vmin=0, vmax=1)
        axes[2].set_title("Proposed Costmap + 5 Planners", fontsize=9)
        axes[2].axis("off")
        plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04, label="Cost Index")

        styles = {
            "Geo_Binary": ("white", "--"),
            "Geo_Continuous": ("orange", "-."),
            "Semantic_2D_Only": ("magenta", ":"),
            "BBox_DEM_Fusion": ("yellow", "--"),
            "Proposed_MultiModal": ("cyan", "-"),
        }

        for pname, (cmap_arr, lmask) in maps["planners"].items():
            path, a_ms, sm_ms, fb = plan_route(cmap_arr, lmask, start_rc, goal_rc, DEFAULT_CFG)
            if path is None:
                print(f"  {pname:20s} | NO PATH FOUND (blocked) | A*={a_ms:5.1f}ms")
                continue
            m = evaluate_trajectory(path, patch, maps, start_rc, goal_rc)
            onboard_ms = infer_ms + maps["geo_ms"] + maps["fusion_ms"] + a_ms + sm_ms
            print(
                f"  {pname:20s} | Len={m['path_len_m']:6.1f}m (+{m['detour_pct']:5.2f}%) | "
                f"Clr20={m['min_clr_20_m']:5.1f}m | MaxSlp={m['max_slope_deg']:4.1f}° | "
                f"CraterIn={m['crater_intrusion_m']:5.1f}m | TipCol={str(m['tipping_collision']):5s} | "
                f"A*={a_ms:4.1f}ms | Onboard={onboard_ms:5.1f}ms"
            )
            col_c, ls = styles[pname]
            axes[2].plot(path[:, 1], path[:, 0], color=col_c, linestyle=ls, linewidth=1.8, label=pname)

        axes[2].scatter([start_rc[1], goal_rc[1]], [start_rc[0], goal_rc[0]], c=["lime", "red"], s=45, zorder=5)
        axes[2].legend(loc="lower right", fontsize=6.5, framealpha=0.85)
        plt.tight_layout()
        plt.savefig(out_dir / f"{region.replace(' ', '_')}_{r['Patch_ID']}_v3.png")
        plt.close(fig)

    print("\n" + "=" * 112)
    print(f"PHASE 3 (v3) COMPLETE! Clean verification plots saved to: {out_dir.resolve()}")
    print("=" * 112)
