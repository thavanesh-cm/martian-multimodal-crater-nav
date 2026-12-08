import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
import torch
from ultralytics import YOLO

from optionB_step2a_build_dataset import (
    ANN_DIR,
    HIRISE_VAL_PATCHES,
    MANIFEST_CSV,
    poly_to_binary_mask,
)
from optionB_step2b_train_and_eval import (
    BLEED_CFG,
    OUT_DIR,
    ZERO_CRATER_PATCHES,
    extract_multiscale_instances_clean,
    load_all_test_patches_and_gt,
    match_1to1,
    prf,
)
from optionB_test_hysteresis import azimuthal_3d_metrics
from stage3_noncircular_benchmark import WEIGHTS_1024

# ==============================================================================
# REWORK STEP 2: STRICT ZERO-SNOOPING EVALUATION OF KAGGLE T4 x2 MODELS
#   1. Calibrates conf STRICTLY on 4 disjoint HiRISE val patches (no snooping!)
#   2. Evaluates FROZEN val-calibrated threshold on 15 unseen HiRISE test patches
#      with 95% Wilson CIs on Precision and Recall.
#   3. Runs strict Leave-One-Region-Out (LORO) CV across the 5 held-out regions.
#   4. Benchmarks TWO fair Pure-DEM baselines (no optical camera):
#        (a) Circularity/Solidity-Filtered Multi-Scale TPI + Azimuthal 3D Gate
#        (b) Synthetic DEM-Hillshade + YOLO11s-seg + Azimuthal 3D Gate
# ==============================================================================
EXTENT_ONLY_CFG = dict(BLEED_CFG)
EXTENT_ONLY_CFG.update({
    "max_extent": 0.90,
    "bleed_min_box_px": 22,
    "bleed_edge_thresh": 1.01,
    "bleed_max_hug_edges": 99,
    "bleed_single_edge_max": 1.01,
})

CONF_GRID = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]


def locate_weight(filename: str, required: bool = True) -> Path | None:
    repo_weights = Path(__file__).resolve().parent.parent / 'weights' / filename
    if repo_weights.exists():
        return repo_weights
    cwd_weights = Path('weights') / filename
    if cwd_weights.exists():
        return cwd_weights

    candidates = [
        Path("runs_optionB") / filename,
        Path(".") / filename,
        Path.home() / "Downloads" / filename,
    ]
    for c in candidates:
        if c.exists():
            print(f"Found weight -> {c.resolve()}")
            return c
    if required:
        raise FileNotFoundError(
            f"Could not find '{filename}'. Download it from Kaggle /kaggle/working/ into "
            f"'runs_optionB/{filename}'."
        )
    print(f"[Note] Optional weight '{filename}' not found — skipping.")
    return None


def wilson_ci(k: int, n: int, z: float = 1.959964) -> str:
    if n <= 0:
        return "[0.000, 0.000]"
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return f"[{max(0.0, center - half):.3f}, {min(1.0, center + half):.3f}]"


def load_disjoint_hirise_val_patches() -> list[dict]:
    """Load the 4 patch-disjoint HiRISE validation patches (zero overlap with train or 5 test regions)."""
    with open(MANIFEST_CSV, newline="") as f:
        rows = list(csv.DictReader(f))
    val_items = []
    tot_gt = 0
    for r in rows:
        pid = r["Patch_ID"]
        if pid not in HIRISE_VAL_PATCHES:
            continue
        gray = cv2.imread(r["PNG_Path"], cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(r["PNG_Path"])
        opt_rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        H, W = gray.shape
        polys = json.loads((ANN_DIR / f"{pid}_ann.json").read_text()).get("polygons_xy", [])
        gt_masks = [poly_to_binary_mask(p, H, W).astype(bool) for p in polys if len(p) >= 3]
        tot_gt += len(gt_masks)
        val_items.append({
            "pid": pid, "region": r["Region"], "opt_rgb": opt_rgb,
            "dx": 1.0, "dy": 1.0, "gt_masks": gt_masks,
        })
    print(f"Loaded {len(val_items)} disjoint HiRISE VAL patches ({tot_gt} GT craters) for leak-free conf calibration.")
    return val_items


def calibrate_conf_on_val(model: YOLO, val_items: list[dict], device: str) -> tuple[float, float]:
    """Select conf threshold strictly maximizing 2D F1 on the 4 disjoint HiRISE val patches."""
    cached = {}
    for it in val_items:
        insts, _, _ = extract_multiscale_instances_clean(
            model, it["opt_rgb"], it["dx"], it["dy"],
            conf_thresh=min(CONF_GRID), device=device, cfg=EXTENT_ONLY_CFG, imgsz=1024
        )
        cached[it["pid"]] = insts

    best_conf, best_f1 = 0.25, -1.0
    for c_thr in CONF_GRID:
        tp_s = fp_s = fn_s = 0
        for it in val_items:
            preds = [x["mask"] for x in cached[it["pid"]] if x["conf"] >= c_thr]
            tp, fp, fn = match_1to1(preds, it["gt_masks"])
            tp_s += tp; fp_s += fp; fn_s += fn
        _, _, f1 = prf(tp_s, fp_s, fn_s)
        if f1 > best_f1:
            best_f1, best_conf = f1, c_thr
    return best_conf, best_f1


def dem_to_hillshade_rgb(z_sm: np.ndarray, valid: np.ndarray, dx: float, dy: float, az_deg: float = 270.0, alt_deg: float = 35.0) -> np.ndarray:
    """Compute synthetic Lambertian hillshade purely from DEM elevation (zero optical camera)."""
    gy, gx = np.gradient(z_sm.astype(np.float64), abs(dy), abs(dx))
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    az = np.radians(az_deg)
    alt = np.radians(alt_deg)
    hs = np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect)
    hs = np.clip(hs, 0.0, 1.0)
    if np.any(valid):
        lo, hi = np.percentile(hs[valid], [1, 99])
        hs = np.clip((hs - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    u8 = np.round(hs * 255.0).astype(np.uint8)
    u8[~valid] = 0
    return cv2.cvtColor(u8, cv2.COLOR_GRAY2RGB)


def score_test_predictions(test_items: list[dict], pred_haz_by_pid: dict, pred_all_by_pid: dict | None = None) -> dict:
    a2d_tp = a2d_fp = a2d_fn = 0
    rh_tp = rh_fp = rh_fn = 0
    ah_tp = ah_fp = ah_fn = 0
    zfp = 0
    hits, fps = [], []

    for it in test_items:
        pid = it["pid"]
        haz_p = pred_haz_by_pid[pid]
        if pred_all_by_pid is not None:
            tp, fp, fn = match_1to1(pred_all_by_pid[pid], it["all_gt"])
            a2d_tp += tp; a2d_fp += fp; a2d_fn += fn

        tp_a, fp_a, fn_a = match_1to1(haz_p, it["haz_gt"])
        ah_tp += tp_a; ah_fp += fp_a; ah_fn += fn_a

        macro_gt = [g for g in it["haz_gt"] if not any(np.array_equal(g, r) for r in it["rover_haz_gt"])]
        rover_p = [
            pm for pm in haz_p
            if not any(
                int(np.logical_and(pm, mg).sum()) / max(int(pm.sum()) + int(mg.sum()) - int(np.logical_and(pm, mg).sum()), 1) >= 0.30
                for mg in macro_gt
            )
        ]
        tp_r, fp_r, fn_r = match_1to1(rover_p, it["rover_haz_gt"])
        rh_tp += tp_r; rh_fp += fp_r; rh_fn += fn_r
        if pid in ZERO_CRATER_PATCHES:
            zfp += len(haz_p)
        if it["rover_haz_gt"]:
            hits.append(f"{pid}:{tp_r}/{len(it['rover_haz_gt'])}")
        if fp_r > 0:
            fps.append(f"{pid}:{fp_r}")

    p2, r2, f2 = prf(a2d_tp, a2d_fp, a2d_fn) if pred_all_by_pid is not None else (0.0, 0.0, 0.0)
    pr, rr, fr = prf(rh_tp, rh_fp, rh_fn)
    pa, ra, fa = prf(ah_tp, ah_fp, ah_fn)
    return {
        "All2D_P": p2, "All2D_R": r2, "All2D_F1": f2,
        "RoverHaz_TP": rh_tp, "RoverHaz_FP": rh_fp, "RoverHaz_FN": rh_fn,
        "RoverHaz_P": pr, "RoverHaz_P_CI95": wilson_ci(rh_tp, rh_tp + rh_fp),
        "RoverHaz_R": rr, "RoverHaz_R_CI95": wilson_ci(rh_tp, rh_tp + rh_fn),
        "RoverHaz_F1": fr,
        "AllHaz_TP": ah_tp, "AllHaz_FP": ah_fp, "AllHaz_F1": fa,
        "ZeroPatch_FP": zfp,
        "Hits": " | ".join(hits),
        "FPs": ", ".join(fps) if fps else "None",
    }


def cache_yolo_on_test(model: YOLO, test_items: list[dict], device: str, use_hillshade: bool = False) -> tuple[dict, float, int]:
    cached = {}
    times = []
    tot_bleed = 0
    for it in test_items:
        pid, p = it["pid"], it["patch"]
        rgb = dem_to_hillshade_rgb(it["z_sm"], it["valid"], p["dx"], p["dy"]) if use_hillshade else p["opt_rgb"]
        insts, ms, nb = extract_multiscale_instances_clean(
            model, rgb, p["dx"], p["dy"],
            conf_thresh=0.10, device=device, cfg=EXTENT_ONLY_CFG, imgsz=1024
        )
        times.append(ms)
        tot_bleed += nb
        for inst in insts:
            inst.update(azimuthal_3d_metrics(inst["mask"], it["z_sm"], it["slope_deg"], it["valid"], p["dx"], p["dy"]))
        cached[pid] = insts
    return cached, round(float(np.mean(times)), 1), tot_bleed


def eval_loro_cv(test_items: list[dict], cached: dict) -> tuple[dict, dict, list[str]]:
    """Strict Leave-One-Region-Out (LORO) CV across the 5 held-out regions (100% leak-free)."""
    regions = sorted({it["region"] for it in test_items})
    single_candidates = [(f"c>={c:.2f}", lambda x, c=c: x["haz"] and x["conf"] >= c) for c in CONF_GRID]
    hyst_candidates = single_candidates + [
        (f"Hyst({ch:.2f}/{cl:.2f})",
         lambda x, ch=ch, cl=cl: x["haz"] and (x["conf"] >= ch or (x["conf"] >= cl and x["opp_pairs"] == 4 and x["frac_pos"] >= 0.99)))
        for ch in [0.30, 0.35, 0.40] for cl in [0.15, 0.20]
    ]

    def run_loro(cand_list):
        pred_haz, pred_all, chosen_log = {}, {}, []
        for hold_reg in regions:
            train_fold = [it for it in test_items if it["region"] != hold_reg]
            test_fold = [it for it in test_items if it["region"] == hold_reg]
            best_name, best_fn, best_f1 = None, None, -1.0
            for cname, cfn in cand_list:
                ph = {it["pid"]: [x["mask"] for x in cached[it["pid"]] if cfn(x)] for it in train_fold}
                sc = score_test_predictions(train_fold, ph)
                if sc["RoverHaz_F1"] > best_f1:
                    best_f1, best_name, best_fn = sc["RoverHaz_F1"], cname, cfn
            chosen_log.append(f"{hold_reg.split()[0]}:{best_name}")
            for it in test_fold:
                pred_haz[it["pid"]] = [x["mask"] for x in cached[it["pid"]] if best_fn(x)]
                pred_all[it["pid"]] = [x["mask"] for x in cached[it["pid"]] if x["conf"] >= 0.25]
        return score_test_predictions(test_items, pred_haz, pred_all), chosen_log

    sc_single, log_s = run_loro(single_candidates)
    sc_hyst, log_h = run_loro(hyst_candidates)
    return sc_single, sc_hyst, log_s + [" || "] + log_h


def eval_fair_pure_dem_tpi(test_items: list[dict]) -> list[dict]:
    """Non-strawman Pure-DEM Multi-Scale TPI Crater Detector (morphological opening + circularity + solidity + 3D gate)."""
    rows = []
    for tpi_thr in [-1.0, -1.5, -2.0]:
        pred_haz, times = {}, []
        for it in test_items:
            pid, p = it["pid"], it["patch"]
            z_sm, slope_deg, valid = it["z_sm"], it["slope_deg"], it["valid"]
            gsd = 0.5 * (abs(p["dx"]) + abs(p["dy"]))
            t0 = time.perf_counter()

            cands = []
            for sig_m in (12.0, 22.0, 38.0, 55.0):
                bg = gaussian_filter(z_sm, sigma=sig_m / max(gsd, 0.1))
                dep = (((z_sm - bg) <= tpi_thr) & valid).astype(np.uint8)
                k_op = max(3, int(round(3.0 / max(gsd, 0.1)))) | 1
                dep = cv2.morphologyEx(dep, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_op, k_op)))
                n_lbl, lbl_map, stats, _ = cv2.connectedComponentsWithStats(dep, connectivity=8)
                for lb in range(1, n_lbl):
                    area_px = int(stats[lb, cv2.CC_STAT_AREA])
                    bw = int(stats[lb, cv2.CC_STAT_WIDTH])
                    bh = int(stats[lb, cv2.CC_STAT_HEIGHT])
                    d_eq_raw = 2.0 * np.sqrt(float(area_px) / np.pi) * gsd
                    if d_eq_raw < 12.0 or d_eq_raw > 220.0:
                        continue
                    if max(bw, bh) / max(min(bw, bh), 1) > 1.55:
                        continue
                    ext = float(area_px) / max(float(bw * bh), 1.0)
                    if ext < 0.52 or ext > 0.88:
                        continue
                    x0, y0 = int(stats[lb, cv2.CC_STAT_LEFT]), int(stats[lb, cv2.CC_STAT_TOP])
                    sub = (lbl_map[y0:y0 + bh, x0:x0 + bw] == lb).astype(np.uint8)
                    cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    if not cnts:
                        continue
                    cnt = max(cnts, key=cv2.contourArea)
                    c_area = float(cv2.contourArea(cnt))
                    perim = float(cv2.arcLength(cnt, True))
                    circ = 4.0 * np.pi * c_area / max(perim * perim, 1.0)
                    sol = c_area / max(float(cv2.contourArea(cv2.convexHull(cnt))), 1.0)
                    if circ < 0.62 or sol < 0.84:
                        continue

                    m = (lbl_map == lb)
                    k_dil = max(3, int(round(0.18 * np.sqrt(area_px)))) | 1
                    m_dil = cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_dil, k_dil))).astype(bool)
                    met = azimuthal_3d_metrics(m_dil, z_sm, slope_deg, valid, p["dx"], p["dy"])
                    if met["haz"] and met["opp_pairs"] >= 3 and met["frac_pos"] >= 0.75:
                        cands.append({"mask": m_dil, "score": met["d_core"] * circ, "area_px": int(m_dil.sum())})

            cands.sort(key=lambda d: d["score"], reverse=True)
            kept = []
            for c in cands:
                m1 = c["mask"]
                if not any(
                    int(np.logical_and(m1, k["mask"]).sum()) / max(c["area_px"] + k["area_px"] - int(np.logical_and(m1, k["mask"]).sum()), 1) > 0.30
                    for k in kept
                ):
                    kept.append(c)

            times.append((time.perf_counter() - t0) * 1000.0)
            pred_haz[pid] = [k["mask"] for k in kept]

        sc = score_test_predictions(test_items, pred_haz)
        sc["Model"] = f"Pure-DEM Circ-TPI (thr={tpi_thr:.1f}m) + 3D Gate"
        sc["Protocol"] = "Zero-Optical Classical"
        sc["Mean_ms"] = round(float(np.mean(times)), 1)
        rows.append(sc)
    return rows


def main():
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 126)
    print(f"REWORK STEP 2: STRICT ZERO-SNOOPING EVALUATION (VAL-CALIBRATED + LORO CV + FAIR PURE-DEM) | device={device.upper()}")
    print("=" * 126)

    val_items = load_disjoint_hirise_val_patches()
    test_items = load_all_test_patches_and_gt()

    fromcoco_pt = locate_weight("optionB_v2_fromcoco_best.pt", required=True)
    warmstart_pt = locate_weight("optionB_v2_warmstart_best.pt", required=False)
    baseline_pt = Path(WEIGHTS_1024)

    summary_rows = []

    print("\n>>> [1/3] Evaluating Fair Classical Pure-DEM Baseline (Circularity/Solidity Multi-Scale TPI + 3D Gate)...")
    summary_rows.extend(eval_fair_pure_dem_tpi(test_items))

    model_specs = [("Baseline_RF_Only_1024", baseline_pt, False)]
    if warmstart_pt is not None:
        model_specs.append(("OptionB_v2_WarmStart", warmstart_pt, False))
    model_specs.append(("OptionB_v2_FromCOCO", fromcoco_pt, False))
    model_specs.append(("Pure-DEM Hillshade + YOLO (FromCOCO)", fromcoco_pt, True))

    print("\n>>> [2/3] Calibrating conf strictly on 4 Disjoint HiRISE VAL patches & evaluating FROZEN on 15 Test Patches...")
    cached_best = None
    for tag, w_path, use_hs in model_specs:
        model = YOLO(str(w_path))
        val_conf, val_f1 = (0.25, 0.0) if use_hs else calibrate_conf_on_val(model, val_items, device)
        cached, mean_ms, _ = cache_yolo_on_test(model, test_items, device, use_hillshade=use_hs)
        if tag == "OptionB_v2_FromCOCO":
            cached_best = cached

        ph_val = {it["pid"]: [x["mask"] for x in cached[it["pid"]] if x["haz"] and x["conf"] >= val_conf] for it in test_items}
        pa_val = {it["pid"]: [x["mask"] for x in cached[it["pid"]] if x["conf"] >= val_conf] for it in test_items}
        sc_val = score_test_predictions(test_items, ph_val, pa_val)
        sc_val["Model"] = tag
        sc_val["Protocol"] = f"FROZEN Val-Calib (c>={val_conf:.2f}, valF1={val_f1:.3f})" if not use_hs else "Zero-Optical Hillshade (c>=0.25)"
        sc_val["Mean_ms"] = mean_ms
        summary_rows.append(sc_val)

        if not use_hs:
            sc_loro_s, sc_loro_h, loro_log = eval_loro_cv(test_items, cached)
            sc_loro_s["Model"] = tag
            sc_loro_s["Protocol"] = "LORO-CV Single-Conf (Leak-Free)"
            sc_loro_s["Mean_ms"] = mean_ms
            summary_rows.append(sc_loro_s)

            sc_loro_h["Model"] = tag
            sc_loro_h["Protocol"] = "LORO-CV Hysteresis (Leak-Free)"
            sc_loro_h["Mean_ms"] = mean_ms
            summary_rows.append(sc_loro_h)
            print(f"  {tag:24s} | Val-Calib c={val_conf:.2f} (val2D_F1={val_f1:.3f}) | LORO: {' '.join(loro_log)}")

    df = pd.DataFrame(summary_rows)
    df.to_csv(OUT_DIR / "rework_step2_zero_snooping_summary.csv", index=False)

    print("\n" + "=" * 144)
    print("ZERO-SNOOPING CROSS-REGION EVALUATION ON 15 UNSEEN HiRISE PATCHES (5 HELD-OUT REGIONS | 321 GT CRATERS | 21 ROVER-SCALE HAZ)")
    print("=" * 144)
    cols = [
        "Model", "Protocol", "All2D_F1", "RoverHaz_TP", "RoverHaz_FP",
        "RoverHaz_P", "RoverHaz_P_CI95", "RoverHaz_R", "RoverHaz_R_CI95",
        "RoverHaz_F1", "AllHaz_F1", "ZeroPatch_FP", "Mean_ms"
    ]
    print(df[cols].to_string(index=False))

    print("\n" + "=" * 126)
    print(">>> [3/3] OptionB_v2_FromCOCO FULL FIXED-THRESHOLD DIAGNOSTIC CURVE")
    print("=" * 126)
    curve_rows = []
    for c_thr in [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45]:
        ph = {it["pid"]: [x["mask"] for x in cached_best[it["pid"]] if x["haz"] and x["conf"] >= c_thr] for it in test_items}
        pa = {it["pid"]: [x["mask"] for x in cached_best[it["pid"]] if x["conf"] >= c_thr] for it in test_items}
        sc = score_test_predictions(test_items, ph, pa)
        sc["conf"] = c_thr
        curve_rows.append(sc)
    df_curve = pd.DataFrame(curve_rows)
    df_curve.to_csv(OUT_DIR / "rework_step2_fromcoco_conf_curve.csv", index=False)
    print(df_curve[[
        "conf", "All2D_P", "All2D_R", "All2D_F1",
        "RoverHaz_TP", "RoverHaz_FP", "RoverHaz_FN",
        "RoverHaz_P", "RoverHaz_R", "RoverHaz_F1", "AllHaz_F1", "ZeroPatch_FP", "Hits", "FPs"
    ]].to_string(index=False))
    print("=" * 126)


if __name__ == "__main__":
    main()
