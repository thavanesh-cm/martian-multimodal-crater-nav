import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import distance_transform_edt
from ultralytics import YOLO

from optionB_step2b_train_and_eval import load_all_test_patches_and_gt
from optionB_test_hysteresis import azimuthal_3d_metrics
from rework_step3_build_multimodal_kaggle import build_multimodal_bgr, stretch_opt_u8
from rework_step4_multimodal_zero_snooping_eval import load_val_items_with_dem
from stage1_annotate_hirise_gt import GT_DIR

# ==============================================================================
# ITEM 1B: STRICT ZERO-SNOOPING EVALUATION OF MATCHED OPTICAL-ONLY CONTROL
# ==============================================================================
MATCHED_OPT_PT = Path("runs_optionB/matched_optical_1024_best.pt")
MM_COCO_PT = Path("runs_optionB/multimodal_fromcoco_1024_best.pt")
OUT_DIR = Path("stage3_final_multimodal_outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

EXTENT_MAX = 0.90
IOU_THR = 0.30
ZERO_HAZ_PATCHES = {"Gale_P1", "Gale_P2", "Gale_P3", "Jezero_P1", "Jezero_P2", "Jezero_P3"}
ZERO_CRATER_PATCHES = {"Gale_P1", "Gale_P3", "Jezero_P1"}


def wilson_ci(k: int, n: int, z: float = 1.959964) -> str:
    if n <= 0:
        return "[0.0, 0.0]"
    p = k / n
    d = 1.0 + (z * z) / n
    c = (p + (z * z) / (2.0 * n)) / d
    h = z * np.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n) / d
    return f"[{max(0.0, c - h) * 100:.1f}, {min(1.0, c + h) * 100:.1f}]"


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int((a & b).sum())
    if inter == 0:
        return 0.0
    return inter / float(int((a | b).sum()))


def match_one_to_one(preds: list[np.ndarray], gts: list[np.ndarray], thr: float = 0.30) -> tuple[int, int, int]:
    if not preds:
        return 0, 0, len(gts)
    if not gts:
        return 0, len(preds), 0
    pairs = []
    for pi, pm in enumerate(preds):
        for gi, gm in enumerate(gts):
            v = mask_iou(pm, gm)
            if v >= thr:
                pairs.append((v, pi, gi))
    pairs.sort(reverse=True)
    used_p, used_g = set(), set()
    for _, pi, gi in pairs:
        if pi not in used_p and gi not in used_g:
            used_p.add(pi)
            used_g.add(gi)
    tp = len(used_p)
    return tp, len(preds) - tp, len(gts) - tp


def predict_1tile(model: YOLO, bgr: np.ndarray, conf_min: float, device: str) -> list[dict]:
    H, W = bgr.shape[:2]
    res = model.predict(bgr, imgsz=1024, conf=conf_min, iou=0.45, device=device, verbose=False, retina_masks=True)[0]
    out = []
    if res.masks is None or res.boxes is None or len(res.boxes) == 0:
        return out
    for m_raw, sc in zip(res.masks.data.cpu().numpy(), res.boxes.conf.cpu().numpy()):
        m_bin = (cv2.resize(m_raw.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST) > 0.5) if m_raw.shape != (H, W) else (m_raw > 0.5)
        ys, xs = np.where(m_bin)
        if ys.size < 20:
            continue
        ext = float(ys.size) / max(float((xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1)), 1.0)
        if ext > EXTENT_MAX:
            continue
        out.append({"mask": m_bin, "conf": float(sc)})
    return out


def make_opt_3ch(opt_gray_u8: np.ndarray) -> np.ndarray:
    s = stretch_opt_u8(opt_gray_u8, use_clahe=False)
    return cv2.merge([s, s, s])


def load_gt_masks(it: dict) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
    pid, p = it["pid"], it["patch"]
    H, W = it["slope_deg"].shape
    gsd = 0.5 * (abs(p["dx"]) + abs(p["dy"]))
    gt_json = json.loads((GT_DIR / f"{pid}_gt.json").read_text())
    all_gt, rov_haz = [], []
    haz_union = np.zeros((H, W), dtype=bool)
    for c in gt_json["craters"]:
        pts = np.round(np.asarray(c["polygon_xy"], dtype=np.float32)).astype(np.int32)
        pts[:, 0] = np.clip(pts[:, 0], 0, W - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, H - 1)
        m = np.zeros((H, W), dtype=np.uint8)
        cv2.fillPoly(m, [pts], 1)
        mb = m.astype(bool)
        all_gt.append(mb)
        if c.get("hazardous", False):
            haz_union |= mb
            d_eq = 2.0 * np.sqrt(float(mb.sum()) / np.pi) * gsd
            if 15.0 <= d_eq <= 200.0:
                rov_haz.append(mb)
    return all_gt, rov_haz, haz_union


def calibrate_on_val(model: YOLO, val_items: list[dict], mode: str, device: str) -> tuple[float, float]:
    cached = []
    for vit in val_items:
        if mode == "matched_opt":
            if "mm_bgr" in vit:
                opt_ch = vit["mm_bgr"][:, :, 2]
                inp = cv2.merge([opt_ch, opt_ch, opt_ch])
            elif "opt_u8" in vit:
                inp = make_opt_3ch(vit["opt_u8"])
            else:
                inp = vit["opt_bgr"]
        else:
            inp = vit["mm_bgr"]
        preds = predict_1tile(model, inp, conf_min=0.15, device=device)
        gt_masks = vit["gt_masks"]
        cached.append((preds, gt_masks))

    best_c, best_f1 = 0.50, -1.0
    for c in [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:
        tp = fp = fn = 0
        for preds, gts in cached:
            pm = [x["mask"] for x in preds if x["conf"] >= c]
            t, f, n = match_one_to_one(pm, gts, IOU_THR)
            tp += t; fp += f; fn += n
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        if f1 > best_f1 + 1e-9:
            best_f1, best_c = f1, c
    return best_c, best_f1


def eval_on_test(model: YOLO, test_items: list[dict], mode: str, conf_thr: float, device: str, label: str) -> dict:
    a_tp = a_fp = a_fn = 0
    h_tp = h_fp = h_fn = 0
    zh_fp = zc_fp = 0
    safe_plain_m2 = 0.0
    false_ko_m2 = 0.0
    hits_log, fp_log = [], []

    for it in test_items:
        pid, p = it["pid"], it["patch"]
        gsd = 0.5 * (abs(p["dx"]) + abs(p["dy"]))
        opt_u8 = p["opt_u8"] if "opt_u8" in p else (cv2.cvtColor(p["opt_rgb"], cv2.COLOR_RGB2GRAY) if p["opt_rgb"].ndim == 3 else p["opt_rgb"])
        inp = make_opt_3ch(opt_u8) if mode == "matched_opt" else build_multimodal_bgr(opt_u8, it["z_sm"], it["valid"], p["dx"], p["dy"], az_deg=270.0, use_clahe=False)

        preds = predict_1tile(model, inp, conf_min=conf_thr, device=device)
        all_gt, rov_haz, gt_haz_union = load_gt_masks(it)

        t2, f2, n2 = match_one_to_one([x["mask"] for x in preds], all_gt, IOU_THR)
        a_tp += t2; a_fp += f2; a_fn += n2

        H, W = it["slope_deg"].shape
        pred_haz_rov = []
        pred_haz_union = np.zeros((H, W), dtype=bool)
        for ins in preds:
            met = azimuthal_3d_metrics(ins["mask"], it["z_sm"], it["slope_deg"], it["valid"], p["dx"], p["dy"])
            if met["haz"]:
                pred_haz_union |= ins["mask"]
                if 15.0 <= met["d_eq"] <= 200.0:
                    pred_haz_rov.append(ins["mask"])

        th, fh, nh = match_one_to_one(pred_haz_rov, rov_haz, IOU_THR)
        h_tp += th; h_fp += fh; h_fn += nh
        if pid in ZERO_HAZ_PATCHES:
            zh_fp += fh
        if pid in ZERO_CRATER_PATCHES:
            zc_fp += fh
        if len(rov_haz) > 0:
            hits_log.append(f"{pid}:{th}/{len(rov_haz)}")
        if fh > 0:
            fp_log.append(f"{pid}:{fh}")

        safe_plain = it["valid"] & (it["slope_deg"] < 20.0) & (~gt_haz_union)
        pred_buf = (distance_transform_edt(~pred_haz_union) * gsd <= 5.0) if np.any(pred_haz_union) else np.zeros((H, W), dtype=bool)
        safe_plain_m2 += float(safe_plain.sum()) * (gsd * gsd)
        false_ko_m2 += float((safe_plain & pred_buf).sum()) * (gsd * gsd)

    all2d_f1 = 2 * a_tp / max(2 * a_tp + a_fp + a_fn, 1)
    hp = h_tp / max(h_tp + h_fp, 1)
    hr = h_tp / max(h_tp + h_fn, 1)
    hf1 = 2 * hp * hr / max(hp + hr, 1e-9)
    fko_pct = 100.0 * false_ko_m2 / max(safe_plain_m2, 1.0)

    print(f"\n[{label}] Val-Frozen c >= {conf_thr:.2f}")
    print(f"  All-Crater 2D (N=321) : TP={a_tp}, FP={a_fp}, FN={a_fn} -> F1={all2d_f1:.4f}")
    print(f"  RoverHaz (N=21)       : TP={h_tp}, FP={h_fp}, FN={h_fn} -> P={hp*100:.1f}% {wilson_ci(h_tp, h_tp+h_fp)} | R={hr*100:.1f}% {wilson_ci(h_tp, h_tp+h_fn)} | F1={hf1:.4f}")
    print(f"  Zero-Hazard FPs (6p)  : {zh_fp} | Zero-Crater FPs (3p): {zc_fp}")
    print(f"  False Keep-Out Area   : {false_ko_m2:,.0f} m^2 / {safe_plain_m2:,.0f} m^2 ({fko_pct:.3f}%)")
    print(f"  Per-Patch Hits        : {' | '.join(hits_log)}")
    print(f"  Per-Patch FPs         : {', '.join(fp_log) if fp_log else 'None'}")

    return {
        "Model": label, "Val_c": conf_thr,
        "All2D_TP": a_tp, "All2D_FP": a_fp, "All2D_FN": a_fn, "All2D_F1": round(all2d_f1, 4),
        "RoverHaz_TP": h_tp, "RoverHaz_FP": h_fp, "RoverHaz_FN": h_fn,
        "RoverHaz_P": round(hp * 100, 1), "RoverHaz_P_CI95": wilson_ci(h_tp, h_tp + h_fp),
        "RoverHaz_R": round(hr * 100, 1), "RoverHaz_R_CI95": wilson_ci(h_tp, h_tp + h_fn),
        "RoverHaz_F1": round(hf1, 4),
        "ZeroHaz6_FP": zh_fp, "ZeroCrater3_FP": zc_fp,
        "False_KeepOut_m2": round(false_ko_m2, 1), "False_KeepOut_Pct": round(fko_pct, 3),
    }


def main():
    if not MATCHED_OPT_PT.exists():
        raise FileNotFoundError(
            f"Missing {MATCHED_OPT_PT}! Download matched_optical_1024_best.pt from Kaggle into runs_optionB/ first."
        )
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    val_items = load_val_items_with_dem()
    test_items = load_all_test_patches_and_gt()

    m_opt = YOLO(str(MATCHED_OPT_PT))
    c_opt, vf1_opt = calibrate_on_val(m_opt, val_items, "matched_opt", device)
    print(f"MatchedOptical_YOLO_1024 -> Val-Calibrated c = {c_opt:.2f} (val 2D F1 = {vf1_opt:.4f})")

    rows = [
        eval_on_test(m_opt, test_items, "matched_opt", c_opt, device, "MatchedOptical_YOLO_1024 (+3D Gate)"),
    ]
    if c_opt != 0.50:
        rows.append(eval_on_test(m_opt, test_items, "matched_opt", 0.50, device, "MatchedOptical_YOLO_1024 @ c=0.50 (+3D Gate)"))

    if MM_COCO_PT.exists():
        m_mm = YOLO(str(MM_COCO_PT))
        rows.append(eval_on_test(m_mm, test_items, "multimodal", 0.50, device, "Proposed Dual-Stage Multimodal (+3D Gate)"))

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "matched_optical_control_eval.csv", index=False)
    print("\nSaved ->", (OUT_DIR / "matched_optical_control_eval.csv").resolve())


if __name__ == "__main__":
    main()
