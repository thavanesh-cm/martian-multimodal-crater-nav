from pathlib import Path
import csv
import json
import time
import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
import matplotlib.pyplot as plt
import torch
from ultralytics import YOLO

from phase3_navigation_engine import (
    PATCHES_CSV,
    DEFAULT_WEIGHTS,
    DEFAULT_CFG,
    load_hirise_patch,
)
from stage1_annotate_hirise_gt import (
    GT_DIR,
    HAZ_RIM_SLOPE_DEG,
    HAZ_DEPTH_M,
    HAZ_DEPTH_SLOPE_DEG,
    poly_to_mask,
)

# ==============================================================================
# STAGE 2A (v2): AZIMUTHAL RIM-ENCLOSURE 3D CONCAVITY GATE + SOLIDITY FILTER
# ==============================================================================
OUT_DIR = Path("stage2a_eval_outputs_v2")
OUT_DIR.mkdir(exist_ok=True)

CONF_THR = 0.25
IMGSZ = 640


def extract_yolo_instances(model: YOLO, opt_rgb: np.ndarray, dx: float, dy: float,
                           device: str, multiscale: bool = True, conf: float = CONF_THR,
                           imgsz: int = IMGSZ, max_crater_frac: float = 0.25):
    """Run 2x2 tiled (or 1x + 2x2 multi-scale) YOLO11s-seg with solidity & mask-IoU NMS."""
    h, w = opt_rgb.shape[:2]
    ov = DEFAULT_CFG["tile_overlap"]
    th = int(round(h * (0.5 + ov * 0.5)))
    tw = int(round(w * (0.5 + ov * 0.5)))

    windows = [
        (0, 0, th, tw),
        (0, w - tw, th, tw),
        (h - th, 0, th, tw),
        (h - th, w - tw, th, tw),
    ]
    if multiscale:
        windows.append((0, 0, h, w))

    tiles = [opt_rgb[r0:r0 + wh, c0:c0 + ww] for (r0, c0, wh, ww) in windows]

    if device == "mps" and torch.backends.mps.is_available():
        torch.mps.synchronize()
    t0 = time.perf_counter()
    results = model.predict(tiles, imgsz=imgsz, conf=conf, device=device, verbose=False)
    if device == "mps" and torch.backends.mps.is_available():
        torch.mps.synchronize()
    infer_ms = (time.perf_counter() - t0) * 1000.0

    min_area_px = 30.0 / (dx * dy)
    max_area_px = max_crater_frac * (h * w)
    raw_cands = []

    for (r0, c0, wh, ww), res in zip(windows, results):
        if res.masks is None or len(res.masks.xy) == 0:
            continue
        scores = res.boxes.conf.cpu().numpy()
        is_full_pass = (wh == h and ww == w)

        for poly, sc in zip(res.masks.xy, scores):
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

            # Geometric quality filters: reject slivers, rectangular box leaks, and broken jagged masks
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
            hull_area = float(cv2.contourArea(hull))
            solidity = area_px / max(hull_area, 1.0)
            if solidity < 0.72:
                continue

            raw_cands.append({
                "mask": m_poly,
                "pts": pts,
                "score": float(sc),
                "area_px": area_px,
                "diam_m": float(2.0 * np.sqrt(area_px * dx * dy / np.pi)),
                "scale": "1x_full" if is_full_pass else "2x2_tile",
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


def classify_old_p90_p10(dem_smooth: np.ndarray, slope_deg: np.ndarray, mask: np.ndarray, dx: float):
    """Old Phase 3/4 raw P90-P10 gate (baseline comparison)."""
    from scipy.ndimage import binary_dilation, binary_erosion
    h, w = dem_smooth.shape
    ys, xs = np.where(mask)
    rim_px = max(1, int(round(3.0 / dx)))
    struct = np.ones((2 * rim_px + 1, 2 * rim_px + 1), dtype=bool)
    r0, r1 = max(0, int(ys.min()) - rim_px - 1), min(h, int(ys.max()) + rim_px + 2)
    c0, c1 = max(0, int(xs.min()) - rim_px - 1), min(w, int(xs.max()) + rim_px + 2)
    m_sub = mask[r0:r1, c0:c1]
    rim_sub = binary_dilation(m_sub, structure=struct) ^ binary_erosion(m_sub, structure=struct)
    if not np.any(rim_sub):
        rim_sub = m_sub
    z_rim = float(np.percentile(dem_smooth[r0:r1, c0:c1][rim_sub], 90))
    z_floor = float(np.percentile(dem_smooth[r0:r1, c0:c1][m_sub], 10))
    depth_m = max(0.0, z_rim - z_floor)
    rim_slope = float(np.percentile(slope_deg[r0:r1, c0:c1][m_sub | rim_sub], 95))
    is_haz = (rim_slope >= 18.0) or (depth_m >= 3.0 and rim_slope >= 13.0)
    return is_haz, depth_m, rim_slope


def classify_azimuthal_concavity(dem_smooth: np.ndarray, slope_deg: np.ndarray,
                                 mask: np.ndarray, dx: float, dy: float):
    """
    Plane-detrended inner-core vs. 8-sector azimuthal rim enclosure gate.
    Robust to raised ejecta rims, 1.3x oversized YOLO polygons, and tilted hillsides,
    while rejecting planar hillsides, convex ridges/mounds, and linear scarps.
    """
    h, w = dem_smooth.shape
    ys, xs = np.where(mask)
    area_m2 = float(len(ys) * dx * dy)
    eq_diam_m = float(2.0 * np.sqrt(area_m2 / np.pi))

    outer_m = min(14.0, max(6.0, 0.18 * eq_diam_m))
    pad_px = max(6, int(round(outer_m / dx)) + 2)
    r0, r1 = max(0, int(ys.min()) - pad_px), min(h, int(ys.max()) + pad_px + 1)
    c0, c1 = max(0, int(xs.min()) - pad_px), min(w, int(xs.max()) + pad_px + 1)

    m_sub = mask[r0:r1, c0:c1]
    dem_sub = dem_smooth[r0:r1, c0:c1]
    slp_sub = slope_deg[r0:r1, c0:c1]
    sh, sw = m_sub.shape

    dist_out = distance_transform_edt(~m_sub, sampling=(dy, dx))
    dist_in = distance_transform_edt(m_sub, sampling=(dy, dx))
    max_in = float(dist_in.max())

    # 1. Fit local regional slope plane to outer background annulus (2m .. outer_m)
    bg_ring = (dist_out >= 2.0) & (dist_out <= outer_m)
    ay, ax = np.where(bg_ring)
    if len(ay) >= 12:
        A = np.column_stack([ax * dx, ay * dy, np.ones_like(ax, dtype=np.float64)])
        b = dem_sub[ay, ax].astype(np.float64)
        coeffs, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        yy, xx = np.mgrid[0:sh, 0:sw]
        z_plane = coeffs[0] * (xx * dx) + coeffs[1] * (yy * dy) + coeffs[2]
        z_det = dem_sub.astype(np.float64) - z_plane
    else:
        z_det = dem_sub.astype(np.float64) - float(np.median(dem_sub))

    # 2. Inner bowl core (central 60% of EDT radius) vs. Rim zone (outer 40% of mask + 3m outside)
    inner_core = m_sub & (dist_in >= 0.40 * max_in)
    if int(inner_core.sum()) < 6:
        inner_core = m_sub
    rim_zone = (m_sub & (dist_in < 0.40 * max_in)) | ((dist_out > 0.0) & (dist_out <= 3.0))

    core_med = float(np.median(z_det[inner_core]))
    core_p15 = float(np.percentile(z_det[inner_core], 15))
    rim_p75 = float(np.percentile(z_det[rim_zone], 75))
    core_drop_m = max(0.0, rim_p75 - core_p15)

    # 3. 8-sector azimuthal enclosure check around core centroid
    cy_l, cx_l = float(np.mean(np.where(inner_core)[0])), float(np.mean(np.where(inner_core)[1]))
    ry, rx = np.where(rim_zone)
    ang = np.arctan2(ry - cy_l, rx - cx_l)
    bins = np.linspace(-np.pi, np.pi, 9)

    sec_drops = [None] * 8
    for k in range(8):
        sel = (ang >= bins[k]) & (ang < bins[k + 1])
        if np.sum(sel) >= 3:
            # Use 75th percentile in each sector so an oversized mask still sees the raised rim crest
            sec_rim = float(np.percentile(z_det[ry[sel], rx[sel]], 75))
            sec_drops[k] = sec_rim - core_med

    valid_drops = [d for d in sec_drops if d is not None]
    n_valid = len(valid_drops)
    encl_frac = sum(d > 0.30 for d in valid_drops) / max(n_valid, 1)

    opp_pairs = 0
    valid_opp = 0
    for k in range(4):
        if sec_drops[k] is not None and sec_drops[k + 4] is not None:
            valid_opp += 1
            if sec_drops[k] > 0.25 and sec_drops[k + 4] > 0.25:
                opp_pairs += 1

    rim_slope_p95 = float(np.percentile(slp_sub[m_sub | rim_zone], 95))

    # Closed bowl criterion: significant detrended drop + multi-axis rim enclosure
    if valid_opp >= 4:
        is_concave_bowl = (core_drop_m >= 0.80) and (opp_pairs >= 3) and (encl_frac >= 0.625)
    else:
        # Border-clipped crater: require strong enclosure on remaining visible sectors
        is_concave_bowl = (core_drop_m >= 0.80) and (encl_frac >= 0.65) and (opp_pairs >= max(1, valid_opp - 1))

    is_haz = is_concave_bowl and (
        (rim_slope_p95 >= HAZ_RIM_SLOPE_DEG)
        or (core_drop_m >= HAZ_DEPTH_M and rim_slope_p95 >= HAZ_DEPTH_SLOPE_DEG)
    )

    metrics = {
        "diam_m": round(eq_diam_m, 1),
        "core_drop_m": round(core_drop_m, 2),
        "encl_frac": round(encl_frac, 2),
        "opp_pairs": opp_pairs,
        "valid_opp": valid_opp,
        "rim_slope_p95": round(rim_slope_p95, 1),
    }
    return is_concave_bowl, is_haz, metrics


def match_instances(pred_masks: list, gt_masks: list, iou_thr: float = 0.30):
    n_p, n_g = len(pred_masks), len(gt_masks)
    if n_p == 0 or n_g == 0:
        return 0, n_p, n_g, set(), set()

    pairs = []
    for i, pm in enumerate(pred_masks):
        pa = int(pm.sum())
        for j, gm in enumerate(gt_masks):
            inter = int(np.logical_and(pm, gm).sum())
            if inter == 0:
                continue
            ga = int(gm.sum())
            iou = inter / max(pa + ga - inter, 1)
            if iou >= iou_thr:
                pairs.append((iou, i, j))
    pairs.sort(reverse=True)

    used_p, used_g = set(), set()
    for iou, i, j in pairs:
        if i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
    tp = len(used_p)
    return tp, n_p - tp, n_g - tp, used_p, used_g


def prf(tp: int, fp: int, fn: int):
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    f1 = 2 * p * r / max(p + r, 1e-9)
    return p, r, f1


def load_patch_gt_masks(pid: str, h: int, w: int):
    data = json.loads((GT_DIR / f"{pid}_gt.json").read_text())
    gt_items = []
    for c in data["craters"]:
        m = poly_to_mask(c["polygon_xy"], h, w)
        gt_items.append({
            "mask": m,
            "poly": np.round(np.array(c["polygon_xy"], dtype=np.float32)).astype(np.int32),
            "diam_m": float(c["diam_m"]),
            "bowl_depth_m": float(c["bowl_depth_m"]),
            "rim_slope_p95": float(c["rim_slope_p95"]),
            "hazardous": bool(c["hazardous"]),
        })
    return gt_items


def save_audit_plot(pid: str, patch: dict, gt_items: list,
                    old_haz_insts: list, new_haz_insts: list, rejected_fp_insts: list):
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 6.2), dpi=180)
    base = cv2.cvtColor(patch["opt_u8"], cv2.COLOR_GRAY2RGB)

    vis_old = base.copy()
    for g in gt_items:
        col = (0, 255, 255) if g["hazardous"] else (80, 220, 120)
        cv2.polylines(vis_old, [g["poly"]], True, col, 2)
    for p in old_haz_insts:
        cv2.polylines(vis_old, [p["pts"]], True, (255, 45, 45), 2)
    axes[0].imshow(vis_old)
    axes[0].set_title(
        f"{pid} — OLD (2x2 + Raw P90-P10)\n"
        f"Cyan=GT Haz ({sum(g['hazardous'] for g in gt_items)}), Red=Pred Haz ({len(old_haz_insts)})",
        fontsize=9.2, fontweight="bold"
    )
    axes[0].axis("off")

    vis_new = base.copy()
    for g in gt_items:
        col = (0, 255, 255) if g["hazardous"] else (80, 220, 120)
        cv2.polylines(vis_new, [g["poly"]], True, col, 2)
    for p in rejected_fp_insts:
        cv2.polylines(vis_new, [p["pts"]], True, (255, 215, 0), 2)
    for p in new_haz_insts:
        cv2.polylines(vis_new, [p["pts"]], True, (255, 45, 45), 2)
    axes[1].imshow(vis_new)
    axes[1].set_title(
        f"{pid} — NEW (Multi-Scale + Azimuthal 3D Gate)\n"
        f"Red=Accepted Haz ({len(new_haz_insts)}), Yellow=3D-Rejected ({len(rejected_fp_insts)})",
        fontsize=9.2, fontweight="bold"
    )
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig(OUT_DIR / f"{pid}_az_concavity_compare.png")
    plt.close(fig)


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = YOLO(str(DEFAULT_WEIGHTS))
    dummy = [np.zeros((560, 560, 3), dtype=np.uint8) for _ in range(4)]
    model.predict(dummy, imgsz=IMGSZ, conf=CONF_THR, device=device, verbose=False)

    with open(PATCHES_CSV, newline="") as f:
        patch_rows = list(csv.DictReader(f))

    configs = ["Old_2x2_RawP90P10", "New_2x2_AzConcavity", "New_MultiScale_AzConcavity"]
    agg_all_haz = {c: {"tp": 0, "fp": 0, "fn": 0, "fp_zero": 0} for c in configs}
    agg_rover_haz = {c: {"tp": 0, "fp": 0, "fn": 0} for c in configs}  # Rover-scale 15m <= D <= 200m

    per_patch_rows = []
    audit_pids = {"Gale_P1", "Gale_P3", "Jezero_P1", "Meridiani_P1", "Oxia_P1", "Oxia_P2", "Oxia_P3"}
    n_gt_rover_haz_total = 0

    print("=" * 118)
    print("STAGE 2A (v2): AZIMUTHAL RIM-ENCLOSURE 3D CONCAVITY GATE ON 15 UNSEEN HiRISE PATCHES")
    print("=" * 118)

    for r in patch_rows:
        pid = r["Patch_ID"]
        patch = load_hirise_patch(r["Region"], int(r["DEM_Col"]), int(r["DEM_Row"]), int(r["Width_px"]), int(r["Height_px"]))
        h, w = patch["dem"].shape
        dx, dy = patch["dx"], patch["dy"]
        gt_items = load_patch_gt_masks(pid, h, w)
        gt_haz_all = [g["mask"] for g in gt_items if g["hazardous"]]
        gt_haz_rover = [g["mask"] for g in gt_items if g["hazardous"] and (15.0 <= g["diam_m"] <= 200.0)]
        n_gt_rover_haz_total += len(gt_haz_rover)
        is_zero_patch = (len(gt_items) == 0)

        dem_s = gaussian_filter(patch["dem"], sigma=(2.0 / dy, 2.0 / dx))
        gy, gx = np.gradient(dem_s, dy, dx)
        slp = np.degrees(np.arctan(np.hypot(gx, gy))).astype(np.float32)

        insts_2x2, _ = extract_yolo_instances(model, patch["opt_rgb"], dx, dy, device, multiscale=False, max_crater_frac=0.12)
        insts_ms, _ = extract_yolo_instances(model, patch["opt_rgb"], dx, dy, device, multiscale=True, max_crater_frac=0.25)

        old_haz = [p for p in insts_2x2 if classify_old_p90_p10(dem_s, slp, p["mask"], dx)[0]]
        az_2x2_haz = [p for p in insts_2x2 if classify_azimuthal_concavity(dem_s, slp, p["mask"], dx, dy)[1]]

        ms_haz, ms_rej = [], []
        for p in insts_ms:
            is_conc, is_haz_c, m_c = classify_azimuthal_concavity(dem_s, slp, p["mask"], dx, dy)
            old_flag, _, _ = classify_old_p90_p10(dem_s, slp, p["mask"], dx)
            p["az_metrics"] = m_c
            if is_haz_c:
                ms_haz.append(p)
            elif old_flag and not is_conc:
                ms_rej.append(p)

        for cname, plist in [
            ("Old_2x2_RawP90P10", old_haz),
            ("New_2x2_AzConcavity", az_2x2_haz),
            ("New_MultiScale_AzConcavity", ms_haz),
        ]:
            tp, fp, fn, _, _ = match_instances([p["mask"] for p in plist], gt_haz_all, iou_thr=0.30)
            agg_all_haz[cname]["tp"] += tp
            agg_all_haz[cname]["fp"] += fp
            agg_all_haz[cname]["fn"] += fn
            if is_zero_patch:
                agg_all_haz[cname]["fp_zero"] += fp

            # Rover-scale evaluation (15m <= D <= 200m)
            plist_r = [p for p in plist if 15.0 <= p["diam_m"] <= 200.0]
            tpr, fpr, fnr, _, _ = match_instances([p["mask"] for p in plist_r], gt_haz_rover, iou_thr=0.30)
            agg_rover_haz[cname]["tp"] += tpr
            agg_rover_haz[cname]["fp"] += fpr
            agg_rover_haz[cname]["fn"] += fnr

        tp_o, fp_o, fn_o, _, _ = match_instances([p["mask"] for p in old_haz], gt_haz_all, iou_thr=0.30)
        tp_n, fp_n, fn_n, _, _ = match_instances([p["mask"] for p in ms_haz], gt_haz_all, iou_thr=0.30)
        print(
            f"  {pid:14s} | GT_Haz={len(gt_haz_all):2d} (Rover={len(gt_haz_rover):2d}) | "
            f"OLD: TP={tp_o:2d} FP={fp_o:2d} FN={fn_o:2d} | "
            f"NEW AzConcave: TP={tp_n:2d} FP={fp_n:2d} FN={fn_n:2d} (3D-Rej={len(ms_rej):2d})"
        )
        per_patch_rows.append({
            "Patch_ID": pid, "Region": r["Region"],
            "GT_Haz_All": len(gt_haz_all), "GT_Haz_Rover": len(gt_haz_rover),
            "Old_TP": tp_o, "Old_FP": fp_o, "Old_FN": fn_o,
            "New_TP": tp_n, "New_FP": fp_n, "New_FN": fn_n,
            "NonConcave_Rejected": len(ms_rej),
        })

        if pid in audit_pids:
            save_audit_plot(pid, patch, gt_items, old_haz, ms_haz, ms_rej)

    print("\n" + "=" * 118)
    print("SUMMARY A: ALL HAZARDOUS GT CRATERS (N=29, INCLUDING 250-800m MACRO-BASINS)")
    print("=" * 118)
    for cname in configs:
        d = agg_all_haz[cname]
        p, r, f1 = prf(d["tp"], d["fp"], d["fn"])
        print(f"  {cname:28s} | TP={d['tp']:2d} FP={d['fp']:2d} FN={d['fn']:2d} | P={p:.3f} R={r:.3f} F1={f1:.3f} | 0-Crater FP={d['fp_zero']:2d}")

    print("\n" + "=" * 118)
    print(f"SUMMARY B: ROVER-SCALE HAZARDOUS GT CRATERS (N={n_gt_rover_haz_total}, 15m <= D <= 200m)")
    print("=" * 118)
    for cname in configs:
        d = agg_rover_haz[cname]
        p, r, f1 = prf(d["tp"], d["fp"], d["fn"])
        print(f"  {cname:28s} | TP={d['tp']:2d} FP={d['fp']:2d} FN={d['fn']:2d} | P={p:.3f} R={r:.3f} F1={f1:.3f}")

    with open(OUT_DIR / "stage2a_v2_eval.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=per_patch_rows[0].keys())
        w.writeheader()
        w.writerows(per_patch_rows)
    print(f"\nSaved v2 audit CSV & plots to: {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
