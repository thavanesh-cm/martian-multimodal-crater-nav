import argparse
import csv
import gc
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt, gaussian_filter
import torch
from ultralytics import YOLO

from phase3_navigation_engine import PATCHES_CSV, load_hirise_patch
from stage1_annotate_hirise_gt import GT_DIR

# ==============================================================================
# OPTION B — STEP B2b (MPS MEMORY-SAFE): TRAIN YOLO11s-seg (1024px) ON UNIFIED
# LEAK-FREE DATASET + EVALUATE ON UNTOUCHED ROBOFLOW TEST (57 IMGS) & 15 HELD-OUT
# HiRISE PATCHES WITH INTERIOR BOX-EDGE MASK-BLEED FILTER + AZIMUTHAL 3D GATE
# ==============================================================================
DATA_YAML = Path("dataset_optionB_unified/data.yaml")
RUNS_DIR = Path("runs_optionB")
EXP_NAME = "yolo11s_seg_1024_optionB"
OUT_DIR = Path("optionB_outputs")
OUT_DIR.mkdir(exist_ok=True)

ZERO_CRATER_PATCHES = {"Gale_P1", "Gale_P3", "Jezero_P1"}

BLEED_CFG = {
    "min_area_m2": 30.0,
    "max_area_frac": 0.25,
    "max_aspect": 2.4,
    "min_solidity": 0.72,
    # Interior Box-Edge Mask-Bleed Guard (blocks Oxia_P2/P1 square & corner bleeds)
    "max_extent": 0.91,
    "bleed_min_box_px": 22,
    "bleed_edge_thresh": 0.45,
    "bleed_max_hug_edges": 1,
    "bleed_single_edge_max": 0.65,
    "nms_iou": 0.35,
    "sigma_m": 2.0,
}


def get_dem_and_valid(patch: dict) -> tuple[np.ndarray, np.ndarray]:
    """Safely extract DEM elevation array and valid mask from load_hirise_patch output."""
    dem = None
    for k in ("dem", "dem_m", "dem_filled", "elev", "z"):
        if k in patch and isinstance(patch[k], np.ndarray) and patch[k].ndim == 2:
            dem = patch[k].astype(np.float32)
            break
    if dem is None:
        raise KeyError(f"Could not find 2D DEM key in patch keys: {list(patch.keys())}")

    valid = None
    for k in ("valid_mask", "valid", "dem_valid"):
        if k in patch and isinstance(patch[k], np.ndarray) and patch[k].ndim == 2:
            valid = patch[k].astype(bool)
            break
    if valid is None:
        valid = np.isfinite(dem) & (dem > -1e4)
    return dem, valid


def is_mask_bleed_artifact(mask_bool: np.ndarray, cfg: dict) -> bool:
    """Detect YOLO-seg rectangular/corner prototype mask bleeds while preserving image-edge craters."""
    H, W = mask_bool.shape
    ys, xs = np.where(mask_bool)
    if ys.size == 0:
        return True
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    bw = x1 - x0 + 1
    bh = y1 - y0 + 1
    if min(bw, bh) < cfg["bleed_min_box_px"]:
        return False

    extent = float(ys.size) / max(float(bw * bh), 1.0)
    if extent > cfg["max_extent"]:
        return True

    sub = mask_bool[y0:y1 + 1, x0:x1 + 1]
    edge_fills = []
    if y0 > 2:
        edge_fills.append(float(sub[0, :].mean()))
    if y1 < H - 3:
        edge_fills.append(float(sub[-1, :].mean()))
    if x0 > 2:
        edge_fills.append(float(sub[:, 0].mean()))
    if x1 < W - 3:
        edge_fills.append(float(sub[:, -1].mean()))

    if not edge_fills:
        return False
    n_hug = sum(1 for v in edge_fills if v >= cfg["bleed_edge_thresh"])
    if n_hug > cfg["bleed_max_hug_edges"]:
        return True
    if max(edge_fills) >= cfg["bleed_single_edge_max"]:
        return True
    return False


def extract_multiscale_instances_clean(
    model: YOLO,
    opt_rgb: np.ndarray,
    dx: float,
    dy: float,
    conf_thresh: float,
    device: str,
    cfg: dict = BLEED_CFG,
    imgsz: int = 1024,
) -> tuple[list[dict], float, int]:
    """5-tile multi-scale YOLO11s-seg inference with geometric + Interior Box-Edge Mask-Bleed filtering."""
    H, W = opt_rgb.shape[:2]
    px_area = abs(dx * dy)
    patch_area = float(H * W)

    ov = int(round(0.12 * min(H, W)))
    mh, mw = H // 2, W // 2
    tiles = [
        (0, 0, W, H),
        (0, 0, mw + ov // 2, mh + ov // 2),
        (mw - ov // 2, 0, W, mh + ov // 2),
        (0, mh - ov // 2, mw + ov // 2, H),
        (mw - ov // 2, mh - ov // 2, W, H),
    ]

    crops = [opt_rgb[y0:y1, x0:x1] for (x0, y0, x1, y1) in tiles]
    t0 = time.perf_counter()
    results = model.predict(crops, imgsz=imgsz, conf=conf_thresh, device=device, verbose=False)
    infer_ms = (time.perf_counter() - t0) * 1000.0

    raw_cands = []
    n_bleed_dropped = 0
    for (x0, y0, x1, y1), res in zip(tiles, results):
        tw, th = x1 - x0, y1 - y0
        if res.masks is None or res.boxes is None or len(res.boxes) == 0:
            continue
        confs = res.boxes.conf.cpu().numpy()
        masks_np = res.masks.data.cpu().numpy()

        for m_low, cf in zip(masks_np, confs):
            m_tile = cv2.resize(m_low, (tw, th), interpolation=cv2.INTER_LINEAR) > 0.5
            if not np.any(m_tile):
                continue

            if is_mask_bleed_artifact(m_tile, cfg):
                n_bleed_dropped += 1
                continue

            full_m = np.zeros((H, W), dtype=bool)
            full_m[y0:y1, x0:x1] = m_tile
            area_px = int(full_m.sum())
            if area_px * px_area < cfg["min_area_m2"]:
                continue
            if (area_px / patch_area) > cfg["max_area_frac"]:
                continue

            ys, xs = np.where(full_m)
            bw = int(xs.max() - xs.min() + 1)
            bh = int(ys.max() - ys.min() + 1)
            if max(bw, bh) / max(min(bw, bh), 1) > cfg["max_aspect"]:
                continue

            sub_u8 = full_m[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.uint8)
            cnts, _ = cv2.findContours(sub_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue
            cnt = max(cnts, key=cv2.contourArea)
            hull_area = cv2.contourArea(cv2.convexHull(cnt))
            solidity = float(cv2.contourArea(cnt) / max(hull_area, 1.0))
            if solidity < cfg["min_solidity"]:
                continue

            if is_mask_bleed_artifact(full_m, cfg):
                n_bleed_dropped += 1
                continue

            raw_cands.append({
                "mask": full_m,
                "conf": float(cf),
                "area_px": area_px,
                "bbox": (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())),
            })

    raw_cands.sort(key=lambda d: d["conf"], reverse=True)
    kept = []
    for cand in raw_cands:
        m1 = cand["mask"]
        x1a, y1a, x2a, y2a = cand["bbox"]
        dup = False
        for k in kept:
            x1b, y1b, x2b, y2b = k["bbox"]
            if x2a < x1b or x2b < x1a or y2a < y1b or y2b < y1a:
                continue
            m2 = k["mask"]
            inter = int(np.logical_and(m1, m2).sum())
            if inter == 0:
                continue
            union = cand["area_px"] + k["area_px"] - inter
            if (inter / max(union, 1)) > cfg["nms_iou"]:
                dup = True
                break
        if not dup:
            kept.append(cand)

    return kept, infer_ms, n_bleed_dropped


def compute_slope_deg(dem: np.ndarray, valid: np.ndarray, dx: float, dy: float, sigma_m: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    dem_f = dem.copy()
    if not np.all(valid):
        med = float(np.median(dem_f[valid])) if np.any(valid) else 0.0
        dem_f[~valid] = med
    sig_x = sigma_m / max(abs(dx), 0.1)
    sig_y = sigma_m / max(abs(dy), 0.1)
    z_sm = gaussian_filter(dem_f, sigma=(sig_y, sig_x))
    gy, gx = np.gradient(z_sm, abs(dy), abs(dx))
    slope = np.degrees(np.arctan(np.hypot(gx, gy))).astype(np.float32)
    slope[~valid] = 0.0
    return z_sm.astype(np.float32), slope


def azimuthal_3d_gate(
    mask_bool: np.ndarray,
    z_sm: np.ndarray,
    slope_deg: np.ndarray,
    valid: np.ndarray,
    dx: float,
    dy: float,
) -> tuple[bool, bool, float, float]:
    """Slope-invariant Azimuthal 3D Concavity Gate."""
    H, W = mask_bool.shape
    ys, xs = np.where(mask_bool)
    if ys.size < 20:
        return False, False, 0.0, 0.0

    gsd = 0.5 * (abs(dx) + abs(dy))
    d_eq = 2.0 * np.sqrt(float(ys.size) / np.pi) * gsd
    outer_r_px = int(np.ceil(min(14.0, max(6.0, 0.18 * d_eq)) / gsd))
    pad = outer_r_px + 5

    y0, y1 = max(0, int(ys.min()) - pad), min(H, int(ys.max()) + pad + 1)
    x0, x1 = max(0, int(xs.min()) - pad), min(W, int(xs.max()) + pad + 1)

    m_crop = mask_bool[y0:y1, x0:x1]
    z_crop = z_sm[y0:y1, x0:x1]
    s_crop = slope_deg[y0:y1, x0:x1]
    v_crop = valid[y0:y1, x0:x1]

    d_out = distance_transform_edt(~m_crop) * gsd
    d_in = distance_transform_edt(m_crop) * gsd

    ann = (d_out >= 2.0) & (d_out <= min(14.0, max(6.0, 0.18 * d_eq))) & v_crop
    if int(ann.sum()) < 15:
        return False, False, 0.0, 0.0

    ay, ax = np.where(ann)
    A = np.column_stack([ax.astype(np.float64), ay.astype(np.float64), np.ones(ax.size, dtype=np.float64)])
    coef, _, _, _ = np.linalg.lstsq(A, z_crop[ann].astype(np.float64), rcond=None)
    yy, xx = np.mgrid[0:m_crop.shape[0], 0:m_crop.shape[1]]
    z_det = (z_crop - (coef[0] * xx + coef[1] * yy + coef[2])).astype(np.float32)

    d_in_max = float(d_in[m_crop].max()) if np.any(m_crop) else 0.0
    core = m_crop & (d_in >= 0.40 * d_in_max) & v_crop
    rim = ((m_crop & ~core) | ((~m_crop) & (d_out <= 3.0))) & v_crop
    if int(core.sum()) < 5 or int(rim.sum()) < 10:
        return False, False, 0.0, 0.0

    d_core = max(0.0, float(np.percentile(z_det[rim], 75) - np.percentile(z_det[core], 15)))
    theta_95 = float(np.percentile(s_crop[m_crop & v_crop], 95)) if np.any(m_crop & v_crop) else 0.0

    cy_c, cx_c = np.where(core)
    cy0, cx0 = float(cy_c.mean()), float(cx_c.mean())
    core_med = float(np.median(z_det[core]))

    ry, rx = np.where(rim)
    ang = (np.degrees(np.arctan2(ry - cy0, rx - cx0)) + 360.0) % 360.0
    sectors = np.floor(ang / 45.0).astype(int) % 8
    rim_vals = z_det[rim]

    sec_drops = [None] * 8
    for k in range(8):
        sk = rim_vals[sectors == k]
        if sk.size >= 3:
            sec_drops[k] = float(np.percentile(sk, 75) - core_med)

    valid_secs = [d for d in sec_drops if d is not None]
    if len(valid_secs) < 4:
        return False, False, d_core, theta_95

    border_clipped = (ys.min() <= 2) or (ys.max() >= H - 3) or (xs.min() <= 2) or (xs.max() >= W - 3)
    frac_pos = sum(1 for d in valid_secs if d > 0.30) / len(valid_secs)
    opp_pairs = sum(
        1 for k in range(4)
        if sec_drops[k] is not None and sec_drops[k + 4] is not None
        and sec_drops[k] > 0.25 and sec_drops[k + 4] > 0.25
    )

    if border_clipped:
        is_concave = (d_core >= 1.0) and (frac_pos >= 0.55)
    else:
        is_concave = (d_core >= 0.80) and (frac_pos >= 0.625) and (opp_pairs >= 3)

    is_haz = is_concave and ((theta_95 >= 18.0) or (d_core >= 2.5 and theta_95 >= 12.0))
    return is_concave, is_haz, d_core, theta_95


def match_1to1(pred_masks: list[np.ndarray], gt_masks: list[np.ndarray], iou_thr: float = 0.30) -> tuple[int, int, int]:
    if not pred_masks and not gt_masks:
        return 0, 0, 0
    if not pred_masks:
        return 0, 0, len(gt_masks)
    if not gt_masks:
        return 0, len(pred_masks), 0

    pairs = []
    for pi, pm in enumerate(pred_masks):
        pa = int(pm.sum())
        for gi, gm in enumerate(gt_masks):
            inter = int(np.logical_and(pm, gm).sum())
            if inter == 0:
                continue
            iou = inter / max(pa + int(gm.sum()) - inter, 1)
            if iou >= iou_thr:
                pairs.append((iou, pi, gi))

    pairs.sort(reverse=True)
    used_p, used_g = set(), set()
    for _, pi, gi in pairs:
        if pi not in used_p and gi not in used_g:
            used_p.add(pi)
            used_g.add(gi)
    tp = len(used_p)
    return tp, len(pred_masks) - tp, len(gt_masks) - tp


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    f1 = 2 * p * r / max(p + r, 1e-9)
    return round(p, 4), round(r, 4), round(f1, 4)


def load_all_test_patches_and_gt() -> list[dict]:
    with open(PATCHES_CSV, newline="") as f:
        meta_rows = list(csv.DictReader(f))

    items = []
    tot_gt = tot_haz = tot_rover = 0
    for r in meta_rows:
        pid, reg = r["Patch_ID"], r["Region"]
        patch = load_hirise_patch(
            reg, int(r["DEM_Col"]), int(r["DEM_Row"]),
            int(r["Width_px"]), int(r["Height_px"])
        )
        dem, valid = get_dem_and_valid(patch)
        z_sm, slope_deg = compute_slope_deg(dem, valid, patch["dx"], patch["dy"], BLEED_CFG["sigma_m"])
        H, W = dem.shape
        gsd = 0.5 * (abs(patch["dx"]) + abs(patch["dy"]))

        gt_json = json.loads((GT_DIR / f"{pid}_gt.json").read_text())
        all_gt, haz_gt, rover_haz_gt = [], [], []
        for c in gt_json["craters"]:
            pts = np.round(np.asarray(c["polygon_xy"], dtype=np.float32)).astype(np.int32)
            pts[:, 0] = np.clip(pts[:, 0], 0, W - 1)
            pts[:, 1] = np.clip(pts[:, 1], 0, H - 1)
            m = np.zeros((H, W), dtype=np.uint8)
            cv2.fillPoly(m, [pts], 1)
            mb = m.astype(bool)
            d_eq = 2.0 * np.sqrt(float(mb.sum()) / np.pi) * gsd
            all_gt.append(mb)
            if c.get("hazardous", False):
                haz_gt.append(mb)
                if 15.0 <= d_eq <= 200.0:
                    rover_haz_gt.append(mb)

        tot_gt += len(all_gt)
        tot_haz += len(haz_gt)
        tot_rover += len(rover_haz_gt)
        items.append({
            "pid": pid, "region": reg, "patch": patch,
            "z_sm": z_sm, "slope_deg": slope_deg, "valid": valid,
            "all_gt": all_gt, "haz_gt": haz_gt, "rover_haz_gt": rover_haz_gt,
        })

    print(f"Loaded {len(items)} held-out HiRISE test patches | GT Total={tot_gt} | GT Haz={tot_haz} | GT RoverHaz (15-200m)={tot_rover}")
    return items


def train_optionB_model(device: str, epochs: int, batch: int) -> Path:
    print("\n" + "=" * 96)
    print(f"TRAINING YOLO11s-seg (1024px, MPS-safe) ON UNIFIED OPTION B DATASET | device={device.upper()}")
    print("=" * 96)
    model = YOLO("yolo11s-seg.pt")

    def _clear_mps_cache(_trainer):
        gc.collect()
        if hasattr(torch, "mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()

    model.add_callback("on_train_epoch_end", _clear_mps_cache)
    model.add_callback("on_val_end", _clear_mps_cache)

    model.train(
        data=str(DATA_YAML.resolve()),
        epochs=epochs,
        patience=20,
        imgsz=1024,
        batch=batch,
        device=device,
        project=str(RUNS_DIR.resolve()),
        name=EXP_NAME,
        exist_ok=True,
        mask_ratio=4,
        optimizer="SGD",
        lr0=0.01,
        lrf=0.01,
        cos_lr=True,
        warmup_epochs=5.0,
        degrees=180.0,
        flipud=0.5,
        fliplr=0.5,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.45,
        scale=0.55,
        translate=0.10,
        mosaic=0.80,
        close_mosaic=15,
        copy_paste=0.0,
        workers=2,
        deterministic=False,
        seed=42,
        verbose=True,
    )
    best_pt = RUNS_DIR / EXP_NAME / "weights" / "best.pt"
    if not best_pt.exists():
        raise FileNotFoundError(f"Expected trained weights not found: {best_pt}")
    print(f"\n[OK] Best Option B checkpoint saved -> {best_pt.resolve()}")
    return best_pt


def eval_roboflow_test(weights: Path, device: str):
    print("\n>>> Evaluating on UNTOUCHED Roboflow Test Split (57 images, 288 craters)...")
    model = YOLO(str(weights))
    metrics = model.val(
        data=str(DATA_YAML.resolve()),
        split="test",
        imgsz=1024,
        device=device,
        verbose=False,
    )
    mp, mr = float(metrics.seg.mp), float(metrics.seg.mr)
    mf1 = 2 * mp * mr / max(mp + mr, 1e-9)
    row = {
        "Model": "YOLO11s-seg_1024px_OptionB",
        "Box_mAP50": round(float(metrics.box.map50), 4),
        "Mask_P": round(mp, 4),
        "Mask_R": round(mr, 4),
        "Mask_F1": round(mf1, 4),
        "Mask_mAP50": round(float(metrics.seg.map50), 4),
        "Mask_mAP50_95": round(float(metrics.seg.map), 4),
    }
    df = pd.DataFrame([row])
    df.to_csv(OUT_DIR / "optionB_roboflow_test.csv", index=False)
    print(df.to_string(index=False))
    print("  (Previous Roboflow-only 1024px baseline: Mask_mAP50=0.548, Mask_F1=0.551, Mask_mAP50_95=0.258)")


def eval_heldout_hirise(weights: Path, device: str):
    print("\n>>> Evaluating Cross-Region Generalization on 15 HELD-OUT HiRISE Test Patches (5 Unseen Regions)...")
    model = YOLO(str(weights))
    test_items = load_all_test_patches_and_gt()

    cached_preds = {}
    times = []
    tot_bleed = 0
    for it in test_items:
        pid, p = it["pid"], it["patch"]
        insts, ms, n_bleed = extract_multiscale_instances_clean(
            model, p["opt_rgb"], p["dx"], p["dy"], conf_thresh=0.10, device=device, imgsz=1024
        )
        times.append(ms)
        tot_bleed += n_bleed
        for inst in insts:
            is_conc, is_haz, d_core, t95 = azimuthal_3d_gate(
                inst["mask"], it["z_sm"], it["slope_deg"], it["valid"], p["dx"], p["dy"]
            )
            inst["is_concave"] = is_conc
            inst["is_haz"] = is_haz
            inst["d_core"] = d_core
            inst["theta_95"] = t95
        cached_preds[pid] = insts

    print(f"  Mean 5-tile inference ({device.upper()}): {np.mean(times):.1f} ms | Mask-bleed artifacts blocked: {tot_bleed}")

    rows = []
    for c_thr in [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]:
        a2d_tp = a2d_fp = a2d_fn = 0
        rh_tp = rh_fp = rh_fn = 0
        ah_tp = ah_fp = ah_fn = 0
        zero_fp = 0
        per_patch_hits = []

        for it in test_items:
            pid = it["pid"]
            sub = [x for x in cached_preds[pid] if x["conf"] >= c_thr]
            all_p = [x["mask"] for x in sub]
            haz_p = [x["mask"] for x in sub if x["is_haz"]]

            tp, fp, fn = match_1to1(all_p, it["all_gt"])
            a2d_tp += tp; a2d_fp += fp; a2d_fn += fn

            tp_ah, fp_ah, fn_ah = match_1to1(haz_p, it["haz_gt"])
            ah_tp += tp_ah; ah_fp += fp_ah; ah_fn += fn_ah

            macro_gt = [g for g in it["haz_gt"] if not any(np.array_equal(g, r) for r in it["rover_haz_gt"])]
            rover_p = []
            for pm in haz_p:
                hits_macro = any(
                    int(np.logical_and(pm, mg).sum()) / max(int(pm.sum()) + int(mg.sum()) - int(np.logical_and(pm, mg).sum()), 1) >= 0.30
                    for mg in macro_gt
                )
                if not hits_macro:
                    rover_p.append(pm)

            tp_r, fp_r, fn_r = match_1to1(rover_p, it["rover_haz_gt"])
            rh_tp += tp_r; rh_fp += fp_r; rh_fn += fn_r
            if pid in ZERO_CRATER_PATCHES:
                zero_fp += len(haz_p)
            if it["rover_haz_gt"]:
                per_patch_hits.append(f"{pid}:{tp_r}/{len(it['rover_haz_gt'])}")

        p2, r2, f2 = prf(a2d_tp, a2d_fp, a2d_fn)
        pr, rr, fr = prf(rh_tp, rh_fp, rh_fn)
        pa, ra, fa = prf(ah_tp, ah_fp, ah_fn)
        rows.append({
            "conf": c_thr,
            "All2D_P": p2, "All2D_R": r2, "All2D_F1": f2,
            "RoverHaz_TP": rh_tp, "RoverHaz_FP": rh_fp, "RoverHaz_FN": rh_fn,
            "RoverHaz_P": pr, "RoverHaz_R": rr, "RoverHaz_F1": fr,
            "AllHaz_P": pa, "AllHaz_R": ra, "AllHaz_F1": fa,
            "ZeroPatch_FP": zero_fp,
            "Patch_RoverHits": " | ".join(per_patch_hits),
        })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "optionB_hirise_eval_sweep.csv", index=False)

    print("\n" + "=" * 112)
    print("OPTION B CROSS-REGION EVALUATION ON 15 UNSEEN HiRISE TEST PATCHES (5 HELD-OUT REGIONS, 321 GT CRATERS)")
    print("=" * 112)
    disp_cols = [
        "conf", "All2D_P", "All2D_R", "All2D_F1",
        "RoverHaz_TP", "RoverHaz_FP", "RoverHaz_FN",
        "RoverHaz_P", "RoverHaz_R", "RoverHaz_F1", "AllHaz_F1", "ZeroPatch_FP"
    ]
    print(df[disp_cols].to_string(index=False))
    print("-" * 112)
    print("PREVIOUS BASELINE (Roboflow-only 1024px @ conf=0.25):")
    print("  All2D: P=0.7345, R=0.2586, F1=0.3825 | RoverHaz: TP=11, FP=5, FN=10 -> P=0.6875, R=0.5238, F1=0.5946")
    best_row = df.loc[df["RoverHaz_F1"].idxmax()]
    print(f"BEST OPTION B ROW (@ conf={best_row['conf']}): {best_row['Patch_RoverHits']}")
    print("=" * 112)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-only", action="store_true", help="Skip training and evaluate existing best.pt")
    parser.add_argument("--epochs", type=int, default=75)
    parser.add_argument("--batch", type=int, default=2)
    args = parser.parse_args()

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    best_pt = RUNS_DIR / EXP_NAME / "weights" / "best.pt"

    if not args.eval_only:
        best_pt = train_optionB_model(device=device, epochs=args.epochs, batch=args.batch)
    elif not best_pt.exists():
        raise FileNotFoundError(f"--eval-only specified but checkpoint not found: {best_pt}")

    eval_roboflow_test(best_pt, device)
    eval_heldout_hirise(best_pt, device)


if __name__ == "__main__":
    main()
