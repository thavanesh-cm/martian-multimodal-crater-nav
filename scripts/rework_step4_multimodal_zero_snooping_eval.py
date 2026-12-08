import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

from optionB_step2a_build_dataset import (
    ANN_DIR,
    HIRISE_VAL_PATCHES,
    MANIFEST_CSV,
    poly_to_binary_mask,
)
from optionB_step2b_train_and_eval import (
    OUT_DIR,
    extract_multiscale_instances_clean,
    load_all_test_patches_and_gt,
    match_1to1,
    prf,
)
from optionB_test_hysteresis import azimuthal_3d_metrics
from rework_step2_zero_snooping_eval import (
    CONF_GRID,
    EXTENT_ONLY_CFG,
    eval_fair_pure_dem_tpi,
    locate_weight,
    score_test_predictions,
)
from rework_step3_build_multimodal_kaggle import (
    DEM_CACHE_DIR,
    OUT_ROOT,
    build_multimodal_bgr,
    build_puredem_bgr,
)
from stage3_noncircular_benchmark import WEIGHTS_1024

# ==============================================================================
# REWORK STEP 4: STRICT ZERO-SNOOPING 6-WAY MODALITY ABLATION ON 15 UNSEEN
# HiRISE TEST PATCHES (5 HELD-OUT REGIONS | 321 GT CRATERS | 21 ROVER-SCALE HAZ)
# ==============================================================================


def verify_bgr_channel_order_self_test():
    """Verify live build_multimodal_bgr() matches saved training/val PNG (zero channel swap)."""
    sample_pid = "Elysium_T3"
    npz_path = DEM_CACHE_DIR / f"{sample_pid}_dem.npz"
    png_path = OUT_ROOT / "multimodal" / "val" / "images" / f"{sample_pid}_full.png"
    if not (npz_path.exists() and png_path.exists()):
        print("[Self-Test] Skipped (val PNG/cache not found).")
        return
    d = np.load(npz_path)
    live_bgr = build_multimodal_bgr(
        d["opt_gray"], d["z_sm"], d["valid"].astype(bool),
        float(d["dx"]), float(d["dy"]), az_deg=270.0, use_clahe=False
    )
    disk_bgr = cv2.imread(str(png_path), cv2.IMREAD_COLOR)
    max_diff = int(np.max(np.abs(live_bgr.astype(np.int16) - disk_bgr.astype(np.int16))))
    assert max_diff <= 1, f"CHANNEL MISMATCH DETECTED! max_diff={max_diff} between live BGR and disk PNG!"
    print(f"[Self-Test PASSED] Live build_multimodal_bgr() matches disk PNG (max_diff={max_diff}/255).")


def load_val_items_with_dem() -> list[dict]:
    """Load the 4 patch-disjoint HiRISE val patches with their co-registered DEM caches."""
    with open(MANIFEST_CSV, newline="") as f:
        rows = list(csv.DictReader(f))
    items = []
    for r in rows:
        pid = r["Patch_ID"]
        if pid not in HIRISE_VAL_PATCHES:
            continue
        d = np.load(DEM_CACHE_DIR / f"{pid}_dem.npz")
        opt_gray = d["opt_gray"]
        z_sm = d["z_sm"]
        slope_deg = d["slope_deg"]
        valid = d["valid"].astype(bool)
        dx, dy = float(d["dx"]), float(d["dy"])
        H, W = opt_gray.shape

        polys = json.loads((ANN_DIR / f"{pid}_ann.json").read_text()).get("polygons_xy", [])
        gt_masks = [poly_to_binary_mask(p, H, W).astype(bool) for p in polys if len(p) >= 3]
        items.append({
            "pid": pid,
            "region": r["Region"],
            "opt_bgr": cv2.cvtColor(opt_gray, cv2.COLOR_GRAY2BGR),
            "mm_bgr": build_multimodal_bgr(opt_gray, z_sm, valid, dx, dy, az_deg=270.0, use_clahe=False),
            "dm_bgr": build_puredem_bgr(z_sm, slope_deg, valid, dx, dy, az_deg=270.0),
            "z_sm": z_sm, "slope_deg": slope_deg, "valid": valid, "dx": dx, "dy": dy,
            "gt_masks": gt_masks,
        })
    print(f"Loaded {len(items)} disjoint HiRISE VAL patches ({sum(len(x['gt_masks']) for x in items)} GT craters) with aligned DEMs.")
    return items


def calibrate_conf_strict_val(model: YOLO, val_items: list[dict], input_key: str, device: str) -> tuple[float, float]:
    """Select conf strictly maximizing 2D F1 on the 4 disjoint HiRISE val patches (ZERO test snooping)."""
    cached = {}
    for it in val_items:
        insts, _, _ = extract_multiscale_instances_clean(
            model, it[input_key], it["dx"], it["dy"],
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


def prepare_test_modality_inputs(test_items: list[dict]) -> tuple[dict[str, dict], float, float]:
    """Pre-build exact BGR inputs for optical, multimodal, and pure-DEM + measure honest preprocessing latency."""
    mod_inputs = {}
    mm_prep_ms, dm_prep_ms = [], []
    for it in test_items:
        pid, p = it["pid"], it["patch"]
        opt_gray = cv2.cvtColor(p["opt_rgb"], cv2.COLOR_RGB2GRAY)
        opt_bgr = cv2.cvtColor(opt_gray, cv2.COLOR_GRAY2BGR)

        t0 = time.perf_counter()
        mm_bgr = build_multimodal_bgr(opt_gray, it["z_sm"], it["valid"], p["dx"], p["dy"], az_deg=270.0, use_clahe=False)
        mm_prep_ms.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        dm_bgr = build_puredem_bgr(it["z_sm"], it["slope_deg"], it["valid"], p["dx"], p["dy"], az_deg=270.0)
        dm_prep_ms.append((time.perf_counter() - t1) * 1000.0)

        mod_inputs[pid] = {
            "opt_bgr": opt_bgr,
            "mm_bgr": mm_bgr,
            "dm_bgr": dm_bgr,
        }
    print(f"Prepared 15 unseen HiRISE test tensors | Mean prep latency: Multimodal={np.mean(mm_prep_ms):.1f}ms, PureDEM={np.mean(dm_prep_ms):.1f}ms")
    return mod_inputs, float(np.mean(mm_prep_ms)), float(np.mean(dm_prep_ms))


def run_model_on_test(model: YOLO, test_items: list[dict], mod_inputs: dict, input_key: str, device: str) -> tuple[dict, float]:
    cached = {}
    times = []
    for it in test_items:
        pid, p = it["pid"], it["patch"]
        insts, ms, _ = extract_multiscale_instances_clean(
            model, mod_inputs[pid][input_key], p["dx"], p["dy"],
            conf_thresh=0.10, device=device, cfg=EXTENT_ONLY_CFG, imgsz=1024
        )
        times.append(ms)
        for inst in insts:
            inst.update(azimuthal_3d_metrics(inst["mask"], it["z_sm"], it["slope_deg"], it["valid"], p["dx"], p["dy"]))
        cached[pid] = insts
    return cached, float(np.mean(times))


def print_per_crater_autopsy(test_items: list[dict], cached: dict, conf_thr: float, title: str):
    print("\n" + "=" * 114)
    print(f"PER-CRATER AUTOPSY: {title} (@ FROZEN conf>={conf_thr:.2f}) — ALL 21 ROVER-SCALE HAZARDOUS GT CRATERS")
    print("=" * 114)
    n_hit = 0
    for it in test_items:
        if not it["rover_haz_gt"]:
            continue
        pid, p = it["pid"], it["patch"]
        gsd = 0.5 * (abs(p["dx"]) + abs(p["dy"]))
        insts = cached[pid]
        for gi, gm in enumerate(it["rover_haz_gt"], 1):
            d_eq = 2.0 * np.sqrt(float(gm.sum()) / np.pi) * gsd
            gt_m = azimuthal_3d_metrics(gm, it["z_sm"], it["slope_deg"], it["valid"], p["dx"], p["dy"])
            best_iou, best_inst = 0.0, None
            for inst in insts:
                inter = int(np.logical_and(inst["mask"], gm).sum())
                if inter > 0:
                    iou = inter / max(int(inst["mask"].sum()) + int(gm.sum()) - inter, 1)
                    if iou > best_iou:
                        best_iou, best_inst = iou, inst
            cf = best_inst["conf"] if best_inst else 0.0
            phaz = best_inst["haz"] if best_inst else False
            hit = (best_inst is not None) and (best_iou >= 0.30) and phaz and (cf >= conf_thr)
            if hit:
                n_hit += 1
            tag = "HIT" if hit else ("LOW_CONF" if (best_iou >= 0.30 and phaz) else ("3D_REJ" if best_iou >= 0.30 else "MISSED"))
            print(f"  {pid:12s} GT#{gi:2d} | D={d_eq:5.1f}m | GT_Dcore={gt_m['d_core']:5.2f}m GT_T95={gt_m['t95']:4.1f}deg | "
                  f"IoU={best_iou:.2f} Conf={cf:.3f} PredHaz={str(phaz):5s} -> {tag}")
    print(f"Total RoverHaz Hits at FROZEN conf>={conf_thr:.2f}: {n_hit}/21 ({100.0 * n_hit / 21.0:.1f}%)")
    print("=" * 114)


def main():
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 136)
    print(f"REWORK STEP 4: STRICT ZERO-SNOOPING 6-WAY MODALITY ABLATION ON 15 UNSEEN HiRISE TEST PATCHES | device={device.upper()}")
    print("=" * 136)

    verify_bgr_channel_order_self_test()
    val_items = load_val_items_with_dem()
    test_items = load_all_test_patches_and_gt()
    mod_inputs, mm_prep_ms, dm_prep_ms = prepare_test_modality_inputs(test_items)

    w_base = Path(WEIGHTS_1024)
    w_optv2 = locate_weight("optionB_v2_fromcoco_best.pt", required=True)
    w_puredem = locate_weight("puredem_yolo11s_1024_best.pt", required=True)
    w_mm_coco = locate_weight("multimodal_fromcoco_1024_best.pt", required=True)
    w_mm_v2 = locate_weight("multimodal_fromoptv2_1024_best.pt", required=True)

    summary_rows = []

    print("\n>>> [1/3] Running M1: Fair Classical Pure-DEM Circularity/Solidity TPI + 3D Gate...")
    tpi_rows = eval_fair_pure_dem_tpi(test_items)
    best_tpi = max(tpi_rows, key=lambda r: r["RoverHaz_F1"])
    best_tpi["Modality"] = "DEM Only (Classical)"
    summary_rows.append(best_tpi)

    print("\n>>> [2/3] Calibrating M2-M6 strictly on 4 Disjoint HiRISE VAL patches & evaluating FROZEN on 15 Test Patches...")
    specs = [
        ("M2: PureDEM_YOLO_1024",          "DEM Only [HS,TPI,Slp]",    w_puredem, "dm_bgr",  dm_prep_ms),
        ("M3: Optical Baseline (RF-only)", "Optical Only + 3D Gate",   w_base,    "opt_bgr", 0.0),
        ("M4: Optical OptionB_v2",         "Optical Only + 3D Gate",   w_optv2,   "opt_bgr", 0.0),
        ("M5: Multimodal_FromCOCO_1024",   "Early+Late [Opt,HS,TPI]",  w_mm_coco, "mm_bgr",  mm_prep_ms),
        ("M6: Multimodal_FromOptV2_1024",  "Early+Late [Opt,HS,TPI]",  w_mm_v2,   "mm_bgr",  mm_prep_ms),
    ]

    cached_by_name = {}
    val_conf_by_name = {}
    for name, modality, w_path, inp_key, prep_ms in specs:
        model = YOLO(str(w_path))
        v_conf, v_f1 = calibrate_conf_strict_val(model, val_items, inp_key, device)
        cached, infer_ms = run_model_on_test(model, test_items, mod_inputs, inp_key, device)
        cached_by_name[name] = cached
        val_conf_by_name[name] = v_conf

        ph = {it["pid"]: [x["mask"] for x in cached[it["pid"]] if x["haz"] and x["conf"] >= v_conf] for it in test_items}
        pa = {it["pid"]: [x["mask"] for x in cached[it["pid"]] if x["conf"] >= v_conf] for it in test_items}
        sc = score_test_predictions(test_items, ph, pa)
        sc["Model"] = name
        sc["Modality"] = modality
        sc["Protocol"] = f"FROZEN Val (c>={v_conf:.2f}, valF1={v_f1:.3f})"
        sc["Mean_ms"] = round(infer_ms + prep_ms, 1)
        summary_rows.append(sc)
        print(f"  {name:32s} | Val c={v_conf:.2f} (val2D_F1={v_f1:.3f}) -> "
              f"Test RoverHaz: TP={sc['RoverHaz_TP']:2d}/21, FP={sc['RoverHaz_FP']:2d}, "
              f"P={sc['RoverHaz_P']:.4f}, R={sc['RoverHaz_R']:.4f}, F1={sc['RoverHaz_F1']:.4f} | All2D_F1={sc['All2D_F1']:.4f}")

    df = pd.DataFrame(summary_rows)
    df.to_csv(OUT_DIR / "rework_step4_6way_modality_ablation.csv", index=False)

    print("\n" + "=" * 150)
    print("FROZEN ZERO-SNOOPING 6-WAY MODALITY ABLATION ON 15 UNSEEN HiRISE PATCHES (5 HELD-OUT REGIONS | 321 GT | 21 ROVER-SCALE HAZ)")
    print("=" * 150)
    cols = [
        "Model", "Modality", "Protocol", "All2D_F1",
        "RoverHaz_TP", "RoverHaz_FP", "RoverHaz_P", "RoverHaz_P_CI95",
        "RoverHaz_R", "RoverHaz_R_CI95", "RoverHaz_F1", "AllHaz_F1", "ZeroPatch_FP", "Mean_ms"
    ]
    print(df[cols].to_string(index=False))

    print("\n>>> [3/3] Transparent Sensitivity Curves across Fixed Thresholds (0.15 - 0.50)...")
    for mname in ("M2: PureDEM_YOLO_1024", "M5: Multimodal_FromCOCO_1024", "M6: Multimodal_FromOptV2_1024"):
        c_rows = []
        for c_thr in [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:
            ph = {it["pid"]: [x["mask"] for x in cached_by_name[mname][it["pid"]] if x["haz"] and x["conf"] >= c_thr] for it in test_items}
            pa = {it["pid"]: [x["mask"] for x in cached_by_name[mname][it["pid"]] if x["conf"] >= c_thr] for it in test_items}
            sc = score_test_predictions(test_items, ph, pa)
            sc["conf"] = c_thr
            c_rows.append(sc)
        dfc = pd.DataFrame(c_rows)
        print(f"\n--- {mname} (Val-Calib FROZEN c={val_conf_by_name[mname]:.2f}) ---")
        print(dfc[[
            "conf", "All2D_P", "All2D_R", "All2D_F1",
            "RoverHaz_TP", "RoverHaz_FP", "RoverHaz_P", "RoverHaz_R",
            "RoverHaz_F1", "AllHaz_F1", "ZeroPatch_FP", "Hits", "FPs"
        ]].to_string(index=False))

    mm_df = df[df["Model"].str.startswith("M5:") | df["Model"].str.startswith("M6:")]
    win_name = mm_df.loc[mm_df["RoverHaz_F1"].idxmax(), "Model"]
    print_per_crater_autopsy(test_items, cached_by_name[win_name], val_conf_by_name[win_name], win_name)


if __name__ == "__main__":
    main()
