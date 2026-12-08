import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
import torch
from ultralytics import YOLO

from phase3_navigation_engine import PATCHES_CSV, DEFAULT_WEIGHTS, DEFAULT_CFG, load_hirise_patch
from stage1_annotate_hirise_gt import (
    GT_DIR,
    HAZ_RIM_SLOPE_DEG,
    HAZ_DEPTH_M,
    HAZ_DEPTH_SLOPE_DEG,
    poly_to_mask,
)
from stage2a_eval_concavity_and_multiscale import (
    extract_yolo_instances,
    match_instances,
    prf,
    load_patch_gt_masks,
)

# ==============================================================================
# STAGE 2B: CONFIDENCE + 3D GATE SWEEP & HIGH-RES YOLO11s-seg (1024px) UPGRADE
# ==============================================================================
DATA_YAML = Path("datasets/mars_crater_unified/data.yaml").resolve()
OUT_DIR = Path("stage2b_upgrade_outputs").resolve()
OUT_DIR.mkdir(exist_ok=True)
RUN_NAME = "yolo11s_seg_1024_hirise_aug"


def classify_azimuthal_concavity_v2(dem_smooth: np.ndarray, slope_deg: np.ndarray,
                                    mask: np.ndarray, dx: float, dy: float):
    """Border-aware azimuthal rim-enclosure 3D concavity gate."""
    h, w = dem_smooth.shape
    ys, xs = np.where(mask)
    area_m2 = float(len(ys) * dx * dy)
    eq_diam_m = float(2.0 * np.sqrt(area_m2 / np.pi))

    touches_border = (
        int(ys.min()) <= 2 or int(ys.max()) >= h - 3
        or int(xs.min()) <= 2 or int(xs.max()) >= w - 3
    )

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

    # Fit regional slope plane to outer background ring (2m .. outer_m)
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

    inner_core = m_sub & (dist_in >= 0.40 * max_in)
    if int(inner_core.sum()) < 6:
        inner_core = m_sub
    rim_zone = (m_sub & (dist_in < 0.40 * max_in)) | ((dist_out > 0.0) & (dist_out <= 3.0))

    core_med = float(np.median(z_det[inner_core]))
    core_p15 = float(np.percentile(z_det[inner_core], 15))
    rim_p75 = float(np.percentile(z_det[rim_zone], 75))
    core_drop_m = max(0.0, rim_p75 - core_p15)

    cy_l, cx_l = float(np.mean(np.where(inner_core)[0])), float(np.mean(np.where(inner_core)[1]))
    ry, rx = np.where(rim_zone)
    ang = np.arctan2(ry - cy_l, rx - cx_l)
    bins = np.linspace(-np.pi, np.pi, 9)

    sec_drops = [None] * 8
    for k in range(8):
        sel = (ang >= bins[k]) & (ang < bins[k + 1])
        if np.sum(sel) >= 3:
            sec_rim = float(np.percentile(z_det[ry[sel], rx[sel]], 75))
            sec_drops[k] = sec_rim - core_med

    valid_drops = [d for d in sec_drops if d is not None]
    encl_frac = sum(d > 0.30 for d in valid_drops) / max(len(valid_drops), 1)

    opp_pairs = 0
    valid_opp = 0
    for k in range(4):
        if sec_drops[k] is not None and sec_drops[k + 4] is not None:
            valid_opp += 1
            if sec_drops[k] > 0.25 and sec_drops[k + 4] > 0.25:
                opp_pairs += 1

    rim_slope_p95 = float(np.percentile(slp_sub[m_sub | rim_zone], 95))

    if touches_border:
        # Border-clipped craters lose opposite-side sectors geometrically; evaluate visible arc
        is_concave_bowl = (core_drop_m >= 1.0) and (encl_frac >= 0.55)
    elif valid_opp >= 4:
        is_concave_bowl = (core_drop_m >= 0.80) and (opp_pairs >= 3) and (encl_frac >= 0.625)
    else:
        is_concave_bowl = (core_drop_m >= 0.80) and (encl_frac >= 0.65) and (opp_pairs >= max(1, valid_opp - 1))

    is_haz = is_concave_bowl and (
        (rim_slope_p95 >= HAZ_RIM_SLOPE_DEG)
        or (core_drop_m >= HAZ_DEPTH_M and rim_slope_p95 >= HAZ_DEPTH_SLOPE_DEG)
    )
    return is_concave_bowl, is_haz


def eval_weights_on_hirise(weights_path: Path, imgsz: int, conf_list: list, label: str, device: str):
    """Evaluate a trained YOLO11s-seg checkpoint across all 15 unseen HiRISE patches."""
    model = YOLO(str(weights_path))
    dummy = [np.zeros((560, 560, 3), dtype=np.uint8) for _ in range(4)]
    model.predict(dummy, imgsz=imgsz, conf=0.25, device=device, verbose=False)

    with open(PATCHES_CSV, newline="") as f:
        patch_rows = list(csv.DictReader(f))

    # Preload patches + GT once
    cache = []
    for r in patch_rows:
        pid = r["Patch_ID"]
        patch = load_hirise_patch(r["Region"], int(r["DEM_Col"]), int(r["DEM_Row"]), int(r["Width_px"]), int(r["Height_px"]))
        h, w = patch["dem"].shape
        dx, dy = patch["dx"], patch["dy"]
        gt_items = load_patch_gt_masks(pid, h, w)
        dem_s = gaussian_filter(patch["dem"], sigma=(2.0 / dy, 2.0 / dx))
        gy, gx = np.gradient(dem_s, dy, dx)
        slp = np.degrees(np.arctan(np.hypot(gx, gy))).astype(np.float32)
        cache.append((pid, patch, gt_items, dem_s, slp))

    print("\n" + "=" * 114)
    print(f"UNSEEN HiRISE CROSS-DOMAIN SWEEP: {label} (imgsz={imgsz}, Multi-Scale + Border-Aware Azimuthal 3D Gate)")
    print("=" * 114)

    rows_out = []
    for conf in conf_list:
        tp_all = fp_all = fn_all = 0
        tp_rov = fp_rov = fn_rov = 0
        tp_2d = fp_2d = fn_2d = 0
        fp_zero = 0
        times = []

        for pid, patch, gt_items, dem_s, slp in cache:
            dx, dy = patch["dx"], patch["dy"]
            insts, t_ms = extract_yolo_instances(
                model, patch["opt_rgb"], dx, dy, device,
                multiscale=True, conf=conf, imgsz=imgsz, max_crater_frac=0.25,
            )
            times.append(t_ms)

            # Raw 2D all-crater metrics
            gt_all_m = [g["mask"] for g in gt_items]
            t2, f2, n2, _, _ = match_instances([p["mask"] for p in insts], gt_all_m, iou_thr=0.30)
            tp_2d += t2; fp_2d += f2; fn_2d += n2

            # 3D Azimuthal Concavity Gated Hazardous Craters
            haz_preds = [p for p in insts if classify_azimuthal_concavity_v2(dem_s, slp, p["mask"], dx, dy)[1]]
            gt_haz_all = [g["mask"] for g in gt_items if g["hazardous"]]
            gt_haz_rov = [g["mask"] for g in gt_items if g["hazardous"] and (15.0 <= g["diam_m"] <= 200.0)]

            ta, fa, na, _, _ = match_instances([p["mask"] for p in haz_preds], gt_haz_all, iou_thr=0.30)
            tp_all += ta; fp_all += fa; fn_all += na
            if len(gt_items) == 0:
                fp_zero += fa

            haz_rov_p = [p for p in haz_preds if 15.0 <= p["diam_m"] <= 200.0]
            tr, fr, nr, _, _ = match_instances([p["mask"] for p in haz_rov_p], gt_haz_rov, iou_thr=0.30)
            tp_rov += tr; fp_rov += fr; fn_rov += nr

        p2, r2, f2 = prf(tp_2d, fp_2d, fn_2d)
        pa, ra, fa_s = prf(tp_all, fp_all, fn_all)
        pr, rr, fr_s = prf(tp_rov, fp_rov, fn_rov)
        mean_ms = float(np.mean(times))

        print(
            f"  conf={conf:.2f} | 2D All (N=321): P={p2:.3f} R={r2:.3f} F1={f2:.3f} | "
            f"Rover Haz (N=21): TP={tp_rov:2d} FP={fp_rov:2d} FN={fn_rov:2d} P={pr:.3f} R={rr:.3f} F1={fr_s:.3f} | "
            f"All Haz F1={fa_s:.3f} | 0-FP={fp_zero:2d} | {mean_ms:5.1f}ms"
        )
        rows_out.append({
            "Model": label, "imgsz": imgsz, "conf": conf,
            "All2D_P": round(p2, 4), "All2D_R": round(r2, 4), "All2D_F1": round(f2, 4),
            "RoverHaz_TP": tp_rov, "RoverHaz_FP": fp_rov, "RoverHaz_FN": fn_rov,
            "RoverHaz_P": round(pr, 4), "RoverHaz_R": round(rr, 4), "RoverHaz_F1": round(fr_s, 4),
            "AllHaz_TP": tp_all, "AllHaz_FP": fp_all, "AllHaz_FN": fn_all,
            "AllHaz_P": round(pa, 4), "AllHaz_R": round(ra, 4), "AllHaz_F1": round(fa_s, 4),
            "ZeroPatch_FP": fp_zero, "Infer_MPS_ms": round(mean_ms, 1),
        })
    return rows_out


def train_yolo11_1024(device: str) -> Path:
    """Train YOLO11s-seg at 1024px on the leak-free Roboflow split with planetary augmentations."""
    print("\n" + "=" * 114)
    print(f"TRAINING YOLO11s-seg @ imgsz=1024 (Planetary 360° Rotation + High-Contrast Shadow Aug) ON {device.upper()}")
    print("=" * 114)

    model = YOLO("yolo11s-seg.pt")
    model.train(
        data=str(DATA_YAML),
        epochs=90,
        patience=25,
        imgsz=1024,
        batch=4,
        device=device,
        project=str(OUT_DIR),
        name=RUN_NAME,
        exist_ok=True,
        seed=42,
        deterministic=True,
        cos_lr=True,
        optimizer="AdamW",
        lr0=0.0012,
        lrf=0.01,
        weight_decay=5e-4,
        # Planetary orbital invariance: nadir craters have arbitrary orientation & solar illumination
        degrees=180.0,
        fliplr=0.5,
        flipud=0.5,
        scale=0.65,
        translate=0.12,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.45,
        mosaic=1.0,
        close_mosaic=15,
        overlap_mask=True,
        mask_ratio=2,   # 2x finer mask prototype resolution (512x512 vs 160x160) for crisp crater rims!
        workers=2,
        verbose=True,
    )

    best_pt = OUT_DIR / RUN_NAME / "weights/best.pt"
    print("\n>>> Evaluating YOLO11s-seg (1024px) on Unseen 57-Image Roboflow TEST Split...")
    eval_m = YOLO(str(best_pt))
    metrics = eval_m.val(data=str(DATA_YAML), split="test", imgsz=1024, device=device, verbose=False)
    box_map50 = float(metrics.box.map50)
    box_map = float(metrics.box.map)
    mask_map50 = float(metrics.seg.map50)
    mask_map = float(metrics.seg.map)
    mask_p = float(metrics.seg.mp)
    mask_r = float(metrics.seg.mr)
    mask_f1 = (2 * mask_p * mask_r) / max(mask_p + mask_r, 1e-9)
    print(
        f"  [ROBOFLOW TEST @ 1024px] Box mAP50={box_map50:.4f} | Box mAP50-95={box_map:.4f} | "
        f"Mask mAP50={mask_map50:.4f} | Mask mAP50-95={mask_map:.4f} | "
        f"P={mask_p:.4f} | R={mask_r:.4f} | F1={mask_f1:.4f}"
    )

    # Save Roboflow test comparison row
    with open(OUT_DIR / "yolo11s_1024_roboflow_test.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "Model", "imgsz", "Box_mAP50", "Box_mAP50_95",
            "Mask_mAP50", "Mask_mAP50_95", "Mask_P", "Mask_R", "Mask_F1",
        ])
        w.writeheader()
        w.writerow({
            "Model": "YOLO11s-seg (1024px + Planetary Aug)",
            "imgsz": 1024,
            "Box_mAP50": round(box_map50, 4),
            "Box_mAP50_95": round(box_map, 4),
            "Mask_mAP50": round(mask_map50, 4),
            "Mask_mAP50_95": round(mask_map, 4),
            "Mask_P": round(mask_p, 4),
            "Mask_R": round(mask_r, 4),
            "Mask_F1": round(mask_f1, 4),
        })
    return best_pt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--diag-only", action="store_true", help="Run 15-sec conf sweep on existing 640px model only")
    parser.add_argument("--train-1024", action="store_true", help="Train YOLO11s-seg @ 1024px and evaluate on both test sets")
    args = parser.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    conf_grid = [0.08, 0.12, 0.15, 0.20, 0.25]

    all_rows = eval_weights_on_hirise(DEFAULT_WEIGHTS, 640, conf_grid, "YOLO11s-seg_640px", device)

    if args.train_1024 and not args.diag_only:
        best_1024 = train_yolo11_1024(device)
        rows_1024 = eval_weights_on_hirise(best_1024, 1024, conf_grid, "YOLO11s-seg_1024px", device)
        all_rows.extend(rows_1024)

    csv_path = OUT_DIR / "stage2b_hirise_conf_sweep.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=all_rows[0].keys())
        w.writeheader()
        w.writerows(all_rows)
    print(f"\nSaved HiRISE sweep CSV to: {csv_path.resolve()}")


if __name__ == "__main__":
    main()
