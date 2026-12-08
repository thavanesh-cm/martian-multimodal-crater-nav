from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import distance_transform_edt
from ultralytics import YOLO

from optionB_step2b_train_and_eval import (
    BLEED_CFG,
    EXP_NAME,
    RUNS_DIR,
    ZERO_CRATER_PATCHES,
    extract_multiscale_instances_clean,
    load_all_test_patches_and_gt,
    match_1to1,
    prf,
)

OPTIONB_PT = RUNS_DIR / EXP_NAME / "weights" / "best.pt"

NO_BLEED_CFG = dict(BLEED_CFG)
NO_BLEED_CFG.update({
    "max_extent": 1.01,
    "bleed_min_box_px": 999999,
    "bleed_edge_thresh": 1.01,
    "bleed_max_hug_edges": 99,
    "bleed_single_edge_max": 1.01,
})


def azimuthal_3d_metrics(mask_bool, z_sm, slope_deg, valid, dx, dy):
    """Return full morphological metrics for principled 2D-3D joint gating analysis."""
    H, W = mask_bool.shape
    ys, xs = np.where(mask_bool)
    if ys.size < 20:
        return {"concave": False, "haz": False, "d_core": 0.0, "t95": 0.0, "frac_pos": 0.0, "opp_pairs": 0, "valid_secs": 0, "border": False, "extent": 1.0, "d_eq": 0.0}

    bw = int(xs.max() - xs.min() + 1)
    bh = int(ys.max() - ys.min() + 1)
    extent = float(ys.size) / max(float(bw * bh), 1.0)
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
        return {"concave": False, "haz": False, "d_core": 0.0, "t95": 0.0, "frac_pos": 0.0, "opp_pairs": 0, "valid_secs": 0, "border": False, "extent": extent, "d_eq": d_eq}

    ay, ax = np.where(ann)
    A = np.column_stack([ax.astype(np.float64), ay.astype(np.float64), np.ones(ax.size, dtype=np.float64)])
    coef, _, _, _ = np.linalg.lstsq(A, z_crop[ann].astype(np.float64), rcond=None)
    yy, xx = np.mgrid[0:m_crop.shape[0], 0:m_crop.shape[1]]
    z_det = (z_crop - (coef[0] * xx + coef[1] * yy + coef[2])).astype(np.float32)

    d_in_max = float(d_in[m_crop].max()) if np.any(m_crop) else 0.0
    core = m_crop & (d_in >= 0.40 * d_in_max) & v_crop
    rim = ((m_crop & ~core) | ((~m_crop) & (d_out <= 3.0))) & v_crop
    if int(core.sum()) < 5 or int(rim.sum()) < 10:
        return {"concave": False, "haz": False, "d_core": 0.0, "t95": 0.0, "frac_pos": 0.0, "opp_pairs": 0, "valid_secs": 0, "border": False, "extent": extent, "d_eq": d_eq}

    d_core = max(0.0, float(np.percentile(z_det[rim], 75) - np.percentile(z_det[core], 15)))
    t95 = float(np.percentile(s_crop[m_crop & v_crop], 95)) if np.any(m_crop & v_crop) else 0.0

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
        return {"concave": False, "haz": False, "d_core": d_core, "t95": t95, "frac_pos": 0.0, "opp_pairs": 0, "valid_secs": len(valid_secs), "border": False, "extent": extent, "d_eq": d_eq}

    border = (ys.min() <= 2) or (ys.max() >= H - 3) or (xs.min() <= 2) or (xs.max() >= W - 3)
    frac_pos = sum(1 for d in valid_secs if d > 0.30) / len(valid_secs)
    opp_pairs = sum(
        1 for k in range(4)
        if sec_drops[k] is not None and sec_drops[k + 4] is not None
        and sec_drops[k] > 0.25 and sec_drops[k + 4] > 0.25
    )

    if border:
        concave = (d_core >= 1.0) and (frac_pos >= 0.55)
    else:
        concave = (d_core >= 0.80) and (frac_pos >= 0.625) and (opp_pairs >= 3)

    haz = concave and ((t95 >= 18.0) or (d_core >= 2.5 and t95 >= 12.0))
    return {
        "concave": concave, "haz": haz, "d_core": d_core, "t95": t95,
        "frac_pos": frac_pos, "opp_pairs": opp_pairs, "valid_secs": len(valid_secs),
        "border": border, "extent": extent, "d_eq": d_eq,
    }


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    test_items = load_all_test_patches_and_gt()
    model = YOLO(str(OPTIONB_PT))

    cand_rows = []
    cached = {}
    for it in test_items:
        pid, p = it["pid"], it["patch"]
        insts, _, _ = extract_multiscale_instances_clean(
            model, p["opt_rgb"], p["dx"], p["dy"],
            conf_thresh=0.08, device=device, cfg=NO_BLEED_CFG, imgsz=1024
        )
        for inst in insts:
            m = azimuthal_3d_metrics(inst["mask"], it["z_sm"], it["slope_deg"], it["valid"], p["dx"], p["dy"])
            inst.update(m)
            if m["haz"]:
                pm = inst["mask"]
                pa = int(pm.sum())
                best_rh = max((int(np.logical_and(pm, g).sum()) / max(pa + int(g.sum()) - int(np.logical_and(pm, g).sum()), 1) for g in it["rover_haz_gt"]), default=0.0)
                best_ah = max((int(np.logical_and(pm, g).sum()) / max(pa + int(g.sum()) - int(np.logical_and(pm, g).sum()), 1) for g in it["haz_gt"]), default=0.0)
                best_all = max((int(np.logical_and(pm, g).sum()) / max(pa + int(g.sum()) - int(np.logical_and(pm, g).sum()), 1) for g in it["all_gt"]), default=0.0)
                tag = "TP_ROVER" if best_rh >= 0.30 else ("TP_MACRO" if best_ah >= 0.30 else ("FP_SHAL_GT" if best_all >= 0.30 else "FP_NONCRAT"))
                cand_rows.append({
                    "Patch": pid, "Tag": tag, "Conf": round(inst["conf"], 3),
                    "Diam": round(m["d_eq"], 1), "D_core": round(m["d_core"], 2),
                    "T95": round(m["t95"], 1), "FracPos": round(m["frac_pos"], 2),
                    "Opp": m["opp_pairs"], "Border": m["border"], "Ext": round(m["extent"], 2),
                })
        cached[pid] = insts

    df_c = pd.DataFrame(cand_rows).sort_values(["Tag", "Conf"], ascending=[True, False])
    print("\n" + "=" * 112)
    print("ALL 3D-HAZARDOUS CANDIDATES AT conf >= 0.08 (TP vs FP MORPHOLOGICAL SIGNATURE)")
    print("=" * 112)
    print(df_c.to_string(index=False))

    print("\n" + "=" * 112)
    print("PRINCIPLED 2D-3D HYSTERESIS GATE COMPARISON (STANDARD conf>=0.35 + HIGH-3D-CONFIDENCE RESCUE)")
    print("=" * 112)
    configs = [
        ("Single-Thresh (conf>=0.35)", lambda x: x["haz"] and x["conf"] >= 0.35),
        ("Hysteresis A: >=0.35 OR (>=0.12 & 4/4 opp & 100% sec & D>=2.0m)",
         lambda x: x["haz"] and (x["conf"] >= 0.35 or (x["conf"] >= 0.12 and x["opp_pairs"] == 4 and x["frac_pos"] >= 0.99 and x["d_core"] >= 2.0))),
        ("Hysteresis B: >=0.35 OR (>=0.08 & 4/4 opp & 100% sec & D>=2.0m)",
         lambda x: x["haz"] and (x["conf"] >= 0.35 or (x["conf"] >= 0.08 and x["opp_pairs"] == 4 and x["frac_pos"] >= 0.99 and x["d_core"] >= 2.0))),
        ("Hysteresis C: >=0.35 OR (>=0.08 & 4/4 opp & >=7/8 sec & D>=2.0m & T95>=18)",
         lambda x: x["haz"] and (x["conf"] >= 0.35 or (x["conf"] >= 0.08 and x["opp_pairs"] == 4 and x["frac_pos"] >= 0.875 and x["d_core"] >= 2.0 and x["t95"] >= 18.0))),
        ("Hysteresis D: >=0.35 OR (>=0.08 & 4/4 opp & 100% sec & D>=2.0m & T95>=18)",
         lambda x: x["haz"] and (x["conf"] >= 0.35 or (x["conf"] >= 0.08 and x["opp_pairs"] == 4 and x["frac_pos"] >= 0.99 and x["d_core"] >= 2.0 and x["t95"] >= 18.0))),
    ]
    for name, fn in configs:
        rh_tp = rh_fp = rh_fn = ah_tp = ah_fp = ah_fn = zfp = 0
        hits = []
        for it in test_items:
            pid = it["pid"]
            haz_p = [x["mask"] for x in cached[pid] if fn(x)]
            tp_a, fp_a, fn_a = match_1to1(haz_p, it["haz_gt"])
            ah_tp += tp_a; ah_fp += fp_a; ah_fn += fn_a
            macro_gt = [g for g in it["haz_gt"] if not any(np.array_equal(g, r) for r in it["rover_haz_gt"])]
            rover_p = [
                pm for pm in haz_p
                if not any(int(np.logical_and(pm, mg).sum()) / max(int(pm.sum()) + int(mg.sum()) - int(np.logical_and(pm, mg).sum()), 1) >= 0.30 for mg in macro_gt)
            ]
            tp_r, fp_r, fn_r = match_1to1(rover_p, it["rover_haz_gt"])
            rh_tp += tp_r; rh_fp += fp_r; rh_fn += fn_r
            if pid in ZERO_CRATER_PATCHES:
                zfp += len(haz_p)
            if it["rover_haz_gt"]:
                hits.append(f"{pid}:{tp_r}/{len(it['rover_haz_gt'])}")
        pr, rr, fr = prf(rh_tp, rh_fp, rh_fn)
        pa, ra, fa = prf(ah_tp, ah_fp, ah_fn)
        print(f"  {name}")
        print(f"    RoverHaz: TP={rh_tp:2d}/21, FP={rh_fp:2d} -> P={pr:.4f}, R={rr:.4f}, F1={fr:.4f} | AllHaz F1={fa:.4f} | ZeroPatch_FP={zfp}")
        print(f"    Hits    : {' | '.join(hits)}")


if __name__ == "__main__":
    main()
