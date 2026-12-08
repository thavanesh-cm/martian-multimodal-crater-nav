import time
import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

from optionB_step2b_train_and_eval import (
    extract_multiscale_instances_clean,
    load_all_test_patches_and_gt,
    match_1to1,
    prf,
)
from optionB_test_hysteresis import azimuthal_3d_metrics
from rework_step2_zero_snooping_eval import (
    CONF_GRID,
    EXTENT_ONLY_CFG,
    locate_weight,
    score_test_predictions,
)
from rework_step4_multimodal_zero_snooping_eval import (
    load_val_items_with_dem,
    prepare_test_modality_inputs,
)

# ==============================================================================
# REWORK STEP 4B (20 SEC): STRICT VAL-CALIBRATED INFERENCE TILING ABLATION
# Compares 1-Tile Native (1000px, exact training scale, ~5x faster) vs. 5-Tile
# ==============================================================================


def run_1tile_native(model: YOLO, bgr: np.ndarray, dx: float, dy: float, conf: float, device: str, cfg: dict) -> tuple[list[dict], float]:
    H, W = bgr.shape[:2]
    px_area = abs(dx * dy)
    t0 = time.perf_counter()
    res = model.predict([bgr], imgsz=1024, conf=conf, device=device, verbose=False)[0]
    ms = (time.perf_counter() - t0) * 1000.0
    if res.masks is None or res.boxes is None or len(res.boxes) == 0:
        return [], ms
    confs = res.boxes.conf.cpu().numpy()
    masks_np = res.masks.data.cpu().numpy()
    out = []
    for m_low, cf in zip(masks_np, confs):
        m = cv2.resize(m_low, (W, H), interpolation=cv2.INTER_LINEAR) > 0.5
        area_px = int(m.sum())
        if area_px * px_area < cfg["min_area_m2"] or (area_px / float(H * W)) > cfg["max_area_frac"]:
            continue
        ys, xs = np.where(m)
        bw, bh = int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)
        if max(bw, bh) / max(min(bw, bh), 1) > cfg["max_aspect"]:
            continue
        if min(bw, bh) >= cfg["bleed_min_box_px"] and (float(area_px) / max(float(bw * bh), 1.0)) > cfg["max_extent"]:
            continue
        sub = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.uint8)
        cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        cnt = max(cnts, key=cv2.contourArea)
        if (cv2.contourArea(cnt) / max(cv2.contourArea(cv2.convexHull(cnt)), 1.0)) < cfg["min_solidity"]:
            continue
        out.append({"mask": m, "conf": float(cf), "area_px": area_px, "bbox": (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))})
    return out, ms


def eval_mode(model: YOLO, val_items: list[dict], test_items: list[dict], mod_inputs: dict, inp_key: str, mode: str, device: str, label: str):
    val_cache = {}
    for it in val_items:
        if mode == "1-tile":
            insts, _ = run_1tile_native(model, it[inp_key], it["dx"], it["dy"], min(CONF_GRID), device, EXTENT_ONLY_CFG)
        else:
            insts, _, _ = extract_multiscale_instances_clean(model, it[inp_key], it["dx"], it["dy"], min(CONF_GRID), device, EXTENT_ONLY_CFG, 1024)
        val_cache[it["pid"]] = insts

    best_c_2d, best_f1_2d = 0.25, -1.0
    for c_thr in CONF_GRID:
        tp_s = fp_s = fn_s = 0
        for it in val_items:
            preds = [x["mask"] for x in val_cache[it["pid"]] if x["conf"] >= c_thr]
            tp, fp, fn = match_1to1(preds, it["gt_masks"])
            tp_s += tp; fp_s += fp; fn_s += fn
        _, _, f1 = prf(tp_s, fp_s, fn_s)
        if f1 > best_f1_2d:
            best_f1_2d, best_c_2d = f1, c_thr

    test_cache = {}
    times = []
    for it in test_items:
        pid, p = it["pid"], it["patch"]
        if mode == "1-tile":
            insts, ms = run_1tile_native(model, mod_inputs[pid][inp_key], p["dx"], p["dy"], 0.10, device, EXTENT_ONLY_CFG)
        else:
            insts, ms, _ = extract_multiscale_instances_clean(model, mod_inputs[pid][inp_key], p["dx"], p["dy"], 0.10, device, EXTENT_ONLY_CFG, 1024)
        times.append(ms)
        for inst in insts:
            inst.update(azimuthal_3d_metrics(inst["mask"], it["z_sm"], it["slope_deg"], it["valid"], p["dx"], p["dy"]))
        test_cache[pid] = insts

    ph = {it["pid"]: [x["mask"] for x in test_cache[it["pid"]] if x["haz"] and x["conf"] >= best_c_2d] for it in test_items}
    pa = {it["pid"]: [x["mask"] for x in test_cache[it["pid"]] if x["conf"] >= best_c_2d] for it in test_items}
    sc = score_test_predictions(test_items, ph, pa)
    sc["Label"] = label
    sc["Tiling"] = mode
    sc["Val_c"] = best_c_2d
    sc["Val_2D_F1"] = round(best_f1_2d, 4)
    sc["YOLO_ms"] = round(float(np.mean(times)), 1)
    return sc


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    val_items = load_val_items_with_dem()
    test_items = load_all_test_patches_and_gt()
    mod_inputs, _, _ = prepare_test_modality_inputs(test_items)

    w_mm_coco = locate_weight("multimodal_fromcoco_1024_best.pt", required=True)
    w_mm_v2 = locate_weight("multimodal_fromoptv2_1024_best.pt", required=True)
    w_puredem = locate_weight("puredem_yolo11s_1024_best.pt", required=True)

    rows = []
    for name, w_path, inp_key in [
        ("PureDEM_YOLO",         w_puredem, "dm_bgr"),
        ("Multimodal_FromCOCO",  w_mm_coco, "mm_bgr"),
        ("Multimodal_FromOptV2", w_mm_v2,   "mm_bgr"),
    ]:
        model = YOLO(str(w_path))
        for mode in ("1-tile", "5-tile"):
            rows.append(eval_mode(model, val_items, test_items, mod_inputs, inp_key, mode, device, name))

    df = pd.DataFrame(rows)
    print("\n" + "=" * 145)
    print("STRICT VAL-CALIBRATED TILING ABLATION: 1-TILE NATIVE (1000px, EXACT TRAIN SCALE) vs. 5-TILE (1000+560px)")
    print("=" * 145)
    print(df[[
        "Label", "Tiling", "Val_c", "Val_2D_F1", "All2D_F1",
        "RoverHaz_TP", "RoverHaz_FP", "RoverHaz_P", "RoverHaz_R", "RoverHaz_F1",
        "AllHaz_F1", "ZeroPatch_FP", "YOLO_ms", "Hits", "FPs"
    ]].to_string(index=False))
    print("=" * 145)


if __name__ == "__main__":
    main()
