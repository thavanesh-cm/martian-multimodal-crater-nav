import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import distance_transform_edt
from scipy.stats import binomtest, wilcoxon
from ultralytics import YOLO

from stage1_annotate_hirise_gt import (
    HAZ_DEPTH_M,
    HAZ_DEPTH_SLOPE_DEG,
    HAZ_RIM_SLOPE_DEG,
    compute_plane_detrended_metrics,
)
from stage3_final_multimodal_5planner import (
    DEFAULT_CFG,
    EXTENT_ONLY_CFG,
    OUT_DIR,
    PLANNERS,
    azimuthal_3d_metrics,
    build_5_costmaps,
    build_multimodal_bgr,
    build_weighted_graph,
    compute_min_turning_radius,
    compute_slope_deg,
    load_all_test_patches_and_gt,
    locate_weight,
    masks_union,
    maxpool_cost,
    plan_route_on_graph,
    run_1tile_native,
    sample_crater_stress_45_routes,
    sample_regional_100_routes,
    score_test_predictions,
    smooth_and_verify_path,
)

FIG_DIR = Path("paper_figures_final_multimodal")
FIG_DIR.mkdir(parents=True, exist_ok=True)
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42


def wilson_ci_str(k: int, n: int, z: float = 1.959964) -> str:
    if n <= 0:
        return "[0.0, 0.0]"
    p = k / n
    d = 1.0 + (z * z) / n
    c = (p + (z * z) / (2.0 * n)) / d
    h = z * np.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n) / d
    return f"[{max(0.0, c - h) * 100:.1f}, {min(1.0, c + h) * 100:.1f}]"


def densify_polyline_cells(path_yx: np.ndarray, H: int, W: int, step_px: float = 0.20):
    """Densify every continuous segment at <=0.20 px so every crossed 1 m cell is visited."""
    pts_list = [path_yx[0:1]]
    for i in range(len(path_yx) - 1):
        p0, p1 = path_yx[i], path_yx[i + 1]
        seg_px = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
        n_sub = max(1, int(np.ceil(seg_px / step_px)))
        if n_sub == 1:
            pts_list.append(p1[None, :])
        else:
            t = np.linspace(0.0, 1.0, n_sub + 1)[1:]
            pts_list.append(p0[None, :] + t[:, None] * (p1 - p0)[None, :])
    dense = np.vstack(pts_list)
    ys = np.clip(np.round(dense[:, 0]).astype(int), 0, H - 1)
    xs = np.clip(np.round(dense[:, 1]).astype(int), 0, W - 1)
    ds_px = np.hypot(np.diff(dense[:, 0]), np.diff(dense[:, 1]))
    return dense, ys, xs, ds_px


def smooth_and_verify_dense(pts_full, cost_full):
    """Savitzky-Golay smoothing with dense cell-by-cell lethal-mask verification."""
    sm_yx, sm_ms, fb = smooth_and_verify_path(pts_full, cost_full)
    if sm_yx is None or len(sm_yx) < 2:
        return sm_yx, sm_ms, fb
    H, W = cost_full.shape
    _, ys, xs, _ = densify_polyline_cells(sm_yx, H, W, step_px=0.20)
    if np.any(cost_full[ys, xs] >= 1.0):
        arr = np.asarray(pts_full, dtype=np.float64)
        segs = np.hypot(np.diff(arr[:, 0]), np.diff(arr[:, 1]))
        cum = np.concatenate([[0.0], np.cumsum(segs)])
        tot_px = float(cum[-1])
        n_dense = max(15, int(round(tot_px / 2.0)))
        s_new = np.linspace(0.0, tot_px, n_dense)
        return np.column_stack([np.interp(s_new, cum, arr[:, 0]), np.interp(s_new, cum, arr[:, 1])]), sm_ms, True
    return sm_yx, sm_ms, fb


def evaluate_dense_no_sentinel(
    path_yx: np.ndarray | None,
    gt_raw_slope: np.ndarray,
    gt_rov_mask: np.ndarray,
    gt_rov_edt_m: np.ndarray | None,
    gsd: float,
    start_full: tuple[int, int],
    goal_full: tuple[int, int],
    gt_tip_deg: float = 25.0,
) -> dict:
    """Dense cell-by-cell (<=0.20 px) native 1.0 m/px GT evaluation; NaN clearance on hazard-free patches."""
    euclid_m = float(np.hypot(goal_full[0] - start_full[0], goal_full[1] - start_full[1])) * gsd
    has_haz = bool(np.any(gt_rov_mask))
    if path_yx is None or len(path_yx) < 2:
        return {
            "Path_Found": False, "Safe_Success": False, "Tipping_Col": False,
            "GT_Crater_Intr": False, "GT_Haz_Intr_m": np.nan,
            "Has_Patch_GT_Haz": has_haz, "Min_GT_Haz_Clr_m": np.nan,
            "Path_Len_m": np.nan, "Detour_Pct": np.nan, "Energy_Proxy_m": np.nan,
            "Max_Slope_deg": np.nan, "Min_Turn_R_m": np.nan,
        }

    H, W = gt_raw_slope.shape
    _, ys, xs, ds_px = densify_polyline_cells(path_yx, H, W, step_px=0.20)
    ds_m = ds_px * gsd
    path_len_m = float(ds_m.sum())
    detour_pct = 100.0 * (path_len_m - euclid_m) / max(euclid_m, 1e-6)

    slp_pts = gt_raw_slope[ys, xs]
    slp_mid = 0.5 * (slp_pts[:-1] + slp_pts[1:])
    energy_m = float(np.sum(ds_m * (1.0 + np.sin(np.radians(np.clip(slp_mid, 0.0, 89.0))))))
    max_slp = float(slp_pts.max())

    in_crat = gt_rov_mask[ys, xs].astype(np.float64)
    intr_m = float(np.sum(ds_m * 0.5 * (in_crat[:-1] + in_crat[1:])))
    min_clr = float(gt_rov_edt_m[ys, xs].min()) if (has_haz and gt_rov_edt_m is not None) else np.nan

    tip_col = max_slp >= gt_tip_deg
    crat_intr = intr_m > 0.5
    return {
        "Path_Found": True, "Safe_Success": (not tip_col) and (not crat_intr),
        "Tipping_Col": tip_col, "GT_Crater_Intr": crat_intr, "GT_Haz_Intr_m": intr_m,
        "Has_Patch_GT_Haz": has_haz, "Min_GT_Haz_Clr_m": min_clr,
        "Path_Len_m": path_len_m, "Detour_Pct": detour_pct, "Energy_Proxy_m": energy_m,
        "Max_Slope_deg": max_slp, "Min_Turn_R_m": compute_min_turning_radius(path_yx, gsd),
    }


def summarize_clean(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for pname in PLANNERS:
        sub = df[df["Planner"] == pname]
        found = sub[sub["Path_Found"]]
        haz_found = found[found["Has_Patch_GT_Haz"]]
        nohaz_sub = sub[~sub["Has_Patch_GT_Haz"]]
        rows.append({
            "Planner": pname,
            "N": len(sub),
            "Found_%": round(100.0 * sub["Path_Found"].mean(), 1),
            "Safe_%": round(100.0 * sub["Safe_Success"].mean(), 1),
            "Tip_%": round(100.0 * sub["Tipping_Col"].mean(), 1),
            "Intr_%": round(100.0 * sub["GT_Crater_Intr"].mean(), 1),
            "Intr_m": round(float(found["GT_Haz_Intr_m"].mean()), 2) if len(found) else np.nan,
            "N_HazClr": len(haz_found),
            "Clr_Haz_m": round(float(haz_found["Min_GT_Haz_Clr_m"].mean()), 2) if len(haz_found) else np.nan,
            "N_NoHaz": len(nohaz_sub),
            "NoHaz_Safe_%": round(100.0 * nohaz_sub["Safe_Success"].mean(), 1) if len(nohaz_sub) else np.nan,
            "Det_%": round(float(found["Detour_Pct"].mean()), 2) if len(found) else np.nan,
            "Det_SD": round(float(found["Detour_Pct"].std(ddof=0)), 2) if len(found) else np.nan,
            "SWDist_m": round(float(found["Energy_Proxy_m"].mean()), 2) if len(found) else np.nan,
            "PkSlp": round(float(found["Max_Slope_deg"].mean()), 2) if len(found) else np.nan,
            "PkSlp_SD": round(float(found["Max_Slope_deg"].std(ddof=0)), 2) if len(found) else np.nan,
            "R95_m": round(float(found["Min_Turn_R_m"].mean()), 2) if len(found) else np.nan,
            "ms": round(float(sub["AStar_ms"].mean()), 2),
        })
    return pd.DataFrame(rows)


def stats_clean(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    prop = df[df["Planner"] == "Proposed_MultiModal"].set_index("Route_ID")
    for base_name in [p for p in PLANNERS if p != "Proposed_MultiModal"]:
        base = df[df["Planner"] == base_name].set_index("Route_ID")
        common = prop.index.intersection(base.index)
        p_s = prop.loc[common, "Safe_Success"].astype(bool)
        b_s = base.loc[common, "Safe_Success"].astype(bool)
        b_cnt = int((p_s & ~b_s).sum())
        c_cnt = int((~p_s & b_s).sum())
        p_mc = float(binomtest(b_cnt, b_cnt + c_cnt, 0.5).pvalue) if (b_cnt + c_cnt) > 0 else 1.0
        rows.append({
            "Baseline": base_name, "Metric": "McNemar_Safe_Success",
            "N_Pair": len(common), "Prop": f"{b_cnt}", "Base": f"{c_cnt}", "p_val": p_mc
        })
        both = common[prop.loc[common, "Path_Found"] & base.loc[common, "Path_Found"]]
        for col in ("Max_Slope_deg", "Detour_Pct", "Energy_Proxy_m", "Min_GT_Haz_Clr_m"):
            vp = prop.loc[both, col].to_numpy(dtype=float)
            vb = base.loc[both, col].to_numpy(dtype=float)
            ok = np.isfinite(vp) & np.isfinite(vb)
            vp, vb = vp[ok], vb[ok]
            diff = vp - vb
            pval = 1.0 if (len(diff) == 0 or np.all(np.abs(diff) < 1e-12)) else float(
                wilcoxon(vp, vb, zero_method="wilcox", alternative="two-sided").pvalue
            )
            rows.append({
                "Baseline": base_name, "Metric": col, "N_Pair": int(len(vp)),
                "Prop": f"{vp.mean():.2f}" if len(vp) else "nan",
                "Base": f"{vb.mean():.2f}" if len(vb) else "nan",
                "p_val": pval,
            })
    return pd.DataFrame(rows)


def score_gate_variant(test_items, pred_dict, pred_all_map, patch_data, name):
    sc = score_test_predictions(test_items, pred_dict, pred_all_map)
    tp = int(sc["RoverHaz_TP"])
    fp = int(sc["RoverHaz_FP"])
    fn = 21 - tp
    safe_m2 = ko_m2 = 0.0
    for it in test_items:
        pid = it["pid"]
        d = patch_data[pid]
        H, W = d["shape"]
        gsd = d["gsd"]
        pred_haz_u = masks_union(pred_dict[pid], (H, W))
        safe_plain = d["valid"] & (d["slope_deg"] < 20.0) & (~d["gt_haz_u"])
        pred_buf = (distance_transform_edt(~pred_haz_u) * gsd <= 5.0) if np.any(pred_haz_u) else np.zeros((H, W), dtype=bool)
        safe_m2 += float(safe_plain.sum()) * gsd * gsd
        ko_m2 += float((safe_plain & pred_buf).sum()) * gsd * gsd
    return {
        "Gate_Variant": name,
        "TP": tp, "FP": fp, "FN": fn,
        "P_%": round(float(sc["RoverHaz_P"]) * 100.0, 1), "P_CI95": wilson_ci_str(tp, tp + fp),
        "R_%": round(float(sc["RoverHaz_R"]) * 100.0, 1), "R_CI95": wilson_ci_str(tp, tp + fn),
        "F1": round(float(sc["RoverHaz_F1"]), 3),
        "ZH6_FP": int(sc["ZeroPatch_FP"]),
        "KeepOut_m2": int(round(ko_m2)),
        "KeepOut_%": round(100.0 * ko_m2 / max(safe_m2, 1.0), 3),
    }


def make_fig3_4row(showcase: dict):
    order = ["Oxia_P2", "Oxia_P1", "Meridiani_P1", "Arcadia_P1"]
    fig, axes = plt.subplots(4, 3, figsize=(14.2, 16.0), dpi=300)
    styles = {
        "Binary_Occupancy": dict(color="#FFFFFF", ls="--", lw=1.4, label="Binary Occ."),
        "Geo_Continuous": dict(color="#FF4C4C", ls="-", lw=2.0, label="Geo-Cont."),
        "Semantic_2D_Only": dict(color="#FF77FF", ls=":", lw=1.6, label="2D-Semantic"),
        "BBox_DEM_Fusion": dict(color="#FFD700", ls="--", lw=1.8, label="BBox+DEM"),
        "Proposed_MultiModal": dict(color="#00F5FF", ls="-", lw=2.3, label="Proposed"),
    }
    for r_idx, pid in enumerate(order):
        sc = showcase[pid]
        ax0, ax1, ax2 = axes[r_idx]
        ov = sc["opt_rgb"].astype(np.float32)
        if np.any(sc["pred_rej_u"]):
            ov[sc["pred_rej_u"]] = ov[sc["pred_rej_u"]] * 0.65 + np.array([40, 220, 90], dtype=np.float32) * 0.35
        if np.any(sc["pred_haz_u"]):
            ov[sc["pred_haz_u"]] = ov[sc["pred_haz_u"]] * 0.50 + np.array([235, 50, 50], dtype=np.float32) * 0.50
        ov_u8 = np.clip(ov, 0, 255).astype(np.uint8)
        if np.any(sc["gt_rov_u"]):
            cnts, _ = cv2.findContours(sc["gt_rov_u"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(ov_u8, cnts, -1, (0, 235, 255), 2)

        ax0.imshow(ov_u8)
        tag = " [FAILURE: Missed Dust-Mantled Craters]" if pid == "Arcadia_P1" else ""
        ax0.set_title(
            f"{sc['Region']} ({pid}) — Route {sc['Route_ID']}{tag}\n"
            f"YOLO+3D Hazards ({sc['n_pred_haz']}) | 3D-Rejected ({sc['n_pred_rej']}) | GT RoverHaz ({sc['n_gt_rov']})",
            fontsize=8.1, fontweight="bold", color="#900C3F" if pid == "Arcadia_P1" else "#111111"
        )
        ax0.axis("off")
        if r_idx == 0:
            handles = [
                Patch(facecolor=(0.92, 0.2, 0.2), edgecolor="white", label="YOLO + 3D Hazard"),
                Patch(facecolor=(0.16, 0.86, 0.35), edgecolor="white", label="YOLO (3D-Rejected)"),
                Patch(facecolor="none", edgecolor="#00EBFF", lw=2.0, label="GT Rover-Scale (15–200 m)"),
            ]
            ax0.legend(handles=handles, loc="lower left", fontsize=7.0, facecolor="#111111", edgecolor="white", labelcolor="white", framealpha=0.82)

        im1 = ax1.imshow(sc["slope_deg"], cmap="inferno", vmin=0, vmax=30)
        ax1.set_title("Physical DEM Slope (°)", fontsize=8.4, fontweight="bold")
        ax1.axis("off")
        cb1 = fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.03)
        cb1.set_label("Slope (°)", fontsize=7.5)
        cb1.ax.tick_params(labelsize=7.0)

        im2 = ax2.imshow(sc["cost_prop"], cmap="viridis", vmin=0, vmax=1.0)
        for pname in PLANNERS:
            tr = sc["trajs"].get(pname)
            if tr is not None and len(tr) >= 2:
                ax2.plot(tr[:, 1], tr[:, 0], **styles[pname])
        sy, sx = sc["start"]
        gy, gx = sc["goal"]
        ax2.scatter([sx], [sy], c="#2ECC71", edgecolor="black", s=38, zorder=10, label="Start")
        ax2.scatter([gx], [gy], c="#E74C3C", edgecolor="black", s=38, zorder=10, label="Goal")
        ax2.set_title(
            f"Fused Costmap + 5 Planners\n"
            f"(Geo-Cont Intr={sc['gc_intr_m']:.1f}m vs Prop={sc['pr_intr_m']:.1f}m | BBox Det={sc['bb_det']:.1f}% vs {sc['pr_det']:.1f}%)",
            fontsize=7.9, fontweight="bold"
        )
        ax2.axis("off")
        cb2 = fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.03)
        cb2.set_label("Cost Index", fontsize=7.5)
        cb2.ax.tick_params(labelsize=7.0)
        if r_idx == 0:
            ax2.legend(loc="lower right", ncol=2, fontsize=6.5, facecolor="#111111", edgecolor="white", labelcolor="white", framealpha=0.82)

    plt.tight_layout(h_pad=1.0, w_pad=0.7)
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig3_multiregion_qualitative_showcase.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved 4-row Figure 3 -> {FIG_DIR / 'fig3_multiregion_qualitative_showcase.pdf'}")


def main():
    t0_all = time.perf_counter()
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 116)
    print(f"4-REVISION AUDIT (CHANGES 1, 2, 3) | device={device.upper()}")
    print("=" * 116)

    test_items = load_all_test_patches_and_gt()
    mm_weights = locate_weight("multimodal_fromcoco_1024_best.pt", required=True)
    model = YOLO(str(mm_weights))

    patch_data = {}
    pred_raw, pred_gt_rule_only, pred_alg1_ds_only, pred_alg1_depth_no8sec, pred_alg1_full = {}, {}, {}, {}, {}

    for it in test_items:
        pid, reg, p = it["pid"], it["region"], it["patch"]
        H, W = it["slope_deg"].shape
        gsd = 0.5 * (abs(p["dx"]) + abs(p["dy"]))
        opt_gray = cv2.cvtColor(p["opt_rgb"], cv2.COLOR_RGB2GRAY)
        raw_dem = p["dem"] if "dem" in p else it["z_sm"]

        _, gt_raw_slope = compute_slope_deg(raw_dem, it["valid"], p["dx"], p["dy"], sigma_m=1.0)
        z_sm, slp_deg = compute_slope_deg(raw_dem, it["valid"], p["dx"], p["dy"], sigma_m=DEFAULT_CFG["sigma_m"])
        mm_bgr = build_multimodal_bgr(opt_gray, z_sm, it["valid"], p["dx"], p["dy"], az_deg=270.0, use_clahe=False)

        insts, _ = run_1tile_native(model, mm_bgr, p["dx"], p["dy"], conf=0.10, device=device, cfg=EXTENT_ONLY_CFG)
        for inst in insts:
            inst.update(azimuthal_3d_metrics(inst["mask"], z_sm, slp_deg, it["valid"], p["dx"], p["dy"]))

        costmaps = build_5_costmaps(slp_deg, it["valid"], gsd, insts, DEFAULT_CFG)
        gt_haz_u = masks_union(it["haz_gt"], (H, W))
        gt_rov_u = masks_union(it["rover_haz_gt"], (H, W))
        gt_rov_edt_m = (distance_transform_edt(~gt_rov_u) * gsd) if np.any(gt_rov_u) else None

        patch_data[pid] = {
            "it": it, "region": reg, "shape": (H, W), "gsd": gsd,
            "raw_dem": raw_dem, "z_sm": z_sm, "slope_deg": slp_deg, "valid": it["valid"],
            "gt_raw_slope": gt_raw_slope, "gt_haz_u": gt_haz_u, "gt_rov_u": gt_rov_u,
            "gt_rov_edt_m": gt_rov_edt_m, "mm_bgr": mm_bgr, "insts": insts, "costmaps": costmaps,
        }

        sub_c = [x for x in insts if x["conf"] >= DEFAULT_CFG["conf"]]
        pred_raw[pid] = [x["mask"] for x in sub_c]
        pred_gt_rule_only[pid] = []
        pred_alg1_ds_only[pid] = []
        pred_alg1_depth_no8sec[pid] = []
        pred_alg1_full[pid] = []

        for x in sub_c:
            assert "d_core" in x and "t95" in x, f"Unexpected keys: {list(x.keys())}"
            m = x["mask"]
            gt_m = compute_plane_detrended_metrics(z_sm, slp_deg, m, p["dx"], p["dy"])
            if gt_m["hazardous"]:
                pred_gt_rule_only[pid].append(m)

            d_core, s95 = float(x["d_core"]), float(x["t95"])
            ds_ok = (s95 >= HAZ_RIM_SLOPE_DEG) or (d_core >= HAZ_DEPTH_M and s95 >= HAZ_DEPTH_SLOPE_DEG)
            if ds_ok:
                pred_alg1_ds_only[pid].append(m)
            d_floor = 1.00 if x.get("border", False) else 0.80
            if ds_ok and (d_core >= d_floor):
                pred_alg1_depth_no8sec[pid].append(m)
            if x["haz"]:
                pred_alg1_full[pid].append(m)

    # --- CHANGE 1 OUTPUT ---
    df_gate = pd.DataFrame([
        score_gate_variant(test_items, pred_raw, pred_raw, patch_data, "1. Ungated Raw Multimodal (c >= 0.50)"),
        score_gate_variant(test_items, pred_gt_rule_only, pred_raw, patch_data, "2a. Stage-1 GT Depth+Slope Rule Alone (no 8-sector)"),
        score_gate_variant(test_items, pred_alg1_ds_only, pred_raw, patch_data, "2b. Alg-1 Depth+Slope Cutoffs Alone (no concavity)"),
        score_gate_variant(test_items, pred_alg1_depth_no8sec, pred_raw, patch_data, "2c. Alg-1 Depth+Slope + D_core Floor (no 8-sector)"),
        score_gate_variant(test_items, pred_alg1_full, pred_raw, patch_data, "3. Full Alg-1 (+ 8-Sector & Opposing-Pair Check)"),
    ])
    df_gate.to_csv(OUT_DIR / "gate_component_ablation.csv", index=False)
    print("\n" + "=" * 116)
    print("CHANGE 1: 3D GATE COMPONENT ABLATION ON IDENTICAL PREDICTED POLYGONS (c >= 0.50, N=21 RoverHaz)")
    print("=" * 116)
    print(df_gate.to_string(index=False))

    # --- CHANGE 3: DENSE REGRADE + NO 999m SENTINEL ---
    def run_dense(routes, use_dense_guard=False):
        k, p_w = int(DEFAULT_CFG["downsample"]), float(DEFAULT_CFG["penalty_P"])
        graph_cache = {}
        for pid in sorted({r["Patch_ID"] for r in routes}):
            d = patch_data[pid]
            for pname in PLANNERS:
                c_ds = maxpool_cost(d["costmaps"][pname], k)
                graph_cache[(pid, pname)] = (build_weighted_graph(c_ds, penalty_P=p_w), c_ds)
        rows = []
        for r in routes:
            pid = r["Patch_ID"]
            d = patch_data[pid]
            for pname in PLANNERS:
                cm = d["costmaps"][pname]
                G, c_ds = graph_cache[(pid, pname)]
                pts, plan_ms = plan_route_on_graph(G, c_ds, d["shape"], r["start"], r["goal"], downsample=k)
                sm_yx, sm_ms, fb = (smooth_and_verify_dense if use_dense_guard else smooth_and_verify_path)(pts, cm)
                ev = evaluate_dense_no_sentinel(
                    sm_yx, d["gt_raw_slope"], d["gt_rov_u"], d["gt_rov_edt_m"],
                    d["gsd"], r["start"], r["goal"], gt_tip_deg=DEFAULT_CFG["gt_tip_deg"]
                )
                ev.update({
                    "Route_ID": r["Route_ID"], "Patch_ID": pid, "Region": r["Region"],
                    "Planner": pname, "AStar_ms": plan_ms, "Smooth_ms": sm_ms, "Smooth_Fallback": fb,
                })
                rows.append(ev)
        return pd.DataFrame(rows)

    routes_3a = sample_regional_100_routes(patch_data, seed=42)
    routes_3b = sample_crater_stress_45_routes(patch_data, seed=1042)

    df_3a_dense = run_dense(routes_3a, use_dense_guard=False)
    df_3b_dense = run_dense(routes_3b, use_dense_guard=False)
    df_3a_dg = run_dense(routes_3a, use_dense_guard=True)
    df_3b_dg = run_dense(routes_3b, use_dense_guard=True)

    sum_3a, st_3a = summarize_clean(df_3a_dense), stats_clean(df_3a_dense)
    sum_3b, st_3b = summarize_clean(df_3b_dense), stats_clean(df_3b_dense)
    df_3a_dense.to_csv(OUT_DIR / "benchmark_3a_dense_raw.csv", index=False)
    df_3b_dense.to_csv(OUT_DIR / "benchmark_3b_dense_raw.csv", index=False)
    sum_3a.to_csv(OUT_DIR / "benchmark_3a_dense_summary.csv", index=False)
    sum_3b.to_csv(OUT_DIR / "benchmark_3b_dense_summary.csv", index=False)
    st_3a.to_csv(OUT_DIR / "benchmark_3a_dense_stats.csv", index=False)
    st_3b.to_csv(OUT_DIR / "benchmark_3b_dense_stats.csv", index=False)

    print("\n" + "=" * 116)
    print("CHANGE 3A: BENCHMARK 3A (N=100) DENSE CELL-BY-CELL REGRADE + SENTINEL-FREE CLEARANCE (Existing Paths)")
    print("=" * 116)
    print(sum_3a.to_string(index=False))
    print("\n--- Benchmark 3A Dense Stats ---")
    print(st_3a.to_string(index=False))

    print("\n" + "=" * 116)
    print("CHANGE 3B: BENCHMARK 3B (N=45) DENSE CELL-BY-CELL REGRADE (Existing Paths)")
    print("=" * 116)
    print(sum_3b.to_string(index=False))
    print("\n--- Benchmark 3B Dense Stats ---")
    print(st_3b.to_string(index=False))

    print("\n--- CHECK: Orig Guard vs Dense Guard Safe% ---")
    print("  3A:", dict(zip(sum_3a["Planner"], sum_3a["Safe_%"])), "vs", dict(zip(summarize_clean(df_3a_dg)["Planner"], summarize_clean(df_3a_dg)["Safe_%"])))
    print("  3B:", dict(zip(sum_3b["Planner"], sum_3b["Safe_%"])), "vs", dict(zip(summarize_clean(df_3b_dg)["Planner"], summarize_clean(df_3b_dg)["Safe_%"])))

    # Benchmark 3C dense regrade
    routes_3c = routes_3a[::6][:15] + routes_3b[::3][:15]
    sens_rows = []
    for param, vals in [("conf", [0.15, 0.30, 0.50, 0.70]), ("penalty_P", [1.0, 2.0, 3.5, 5.0, 10.0]), ("downsample", [1, 2, 4, 8]), ("sigma_m", [1.0, 2.0, 3.0, 5.0])]:
        for val in vals:
            cfg_s = dict(DEFAULT_CFG)
            cfg_s[param] = val
            k_s, p_s = int(cfg_s["downsample"]), float(cfg_s["penalty_P"])
            g_tmp, cm_tmp = {}, {}
            for pid in sorted({r["Patch_ID"] for r in routes_3c}):
                d = patch_data[pid]
                if param == "sigma_m":
                    _, slp_s = compute_slope_deg(d["raw_dem"], d["valid"], d["it"]["patch"]["dx"], d["it"]["patch"]["dy"], sigma_m=float(val))
                    cm_p = build_5_costmaps(slp_s, d["valid"], d["gsd"], d["insts"], cfg_s)["Proposed_MultiModal"]
                elif param == "conf":
                    cm_p = build_5_costmaps(d["slope_deg"], d["valid"], d["gsd"], d["insts"], cfg_s)["Proposed_MultiModal"]
                else:
                    cm_p = d["costmaps"]["Proposed_MultiModal"]
                c_ds = maxpool_cost(cm_p, k_s)
                cm_tmp[pid] = cm_p
                g_tmp[pid] = (build_weighted_graph(c_ds, penalty_P=p_s), c_ds)
            recs = []
            for r in routes_3c:
                d = patch_data[r["Patch_ID"]]
                G, c_ds = g_tmp[r["Patch_ID"]]
                pts, a_ms = plan_route_on_graph(G, c_ds, d["shape"], r["start"], r["goal"], downsample=k_s)
                sm_yx, _, _ = smooth_and_verify_path(pts, cm_tmp[r["Patch_ID"]])
                ev = evaluate_dense_no_sentinel(sm_yx, d["gt_raw_slope"], d["gt_rov_u"], d["gt_rov_edt_m"], d["gsd"], r["start"], r["goal"])
                ev["AStar_ms"] = a_ms
                recs.append(ev)
            df_s = pd.DataFrame(recs)
            f_s = df_s[df_s["Path_Found"]]
            sens_rows.append({
                "Param": param, "Value": val,
                "Found_%": round(100.0 * df_s["Path_Found"].mean(), 1),
                "Safe_%": round(100.0 * df_s["Safe_Success"].mean(), 1),
                "Tip_%": round(100.0 * df_s["Tipping_Col"].mean(), 1),
                "Intr_%": round(100.0 * df_s["GT_Crater_Intr"].mean(), 1),
                "Intr_m": round(float(f_s["GT_Haz_Intr_m"].mean()), 2),
                "Det_%": round(float(f_s["Detour_Pct"].mean()), 2),
                "PkSlp": round(float(f_s["Max_Slope_deg"].mean()), 2),
                "ms": round(float(df_s["AStar_ms"].mean()), 2),
            })
    df_3c = pd.DataFrame(sens_rows)
    df_3c.to_csv(OUT_DIR / "benchmark_3c_dense_sensitivity.csv", index=False)
    print("\n" + "=" * 116)
    print("CHANGE 3C: BENCHMARK 3C (N=30) DENSE CELL-BY-CELL REGRADE")
    print("=" * 116)
    print(df_3c.to_string(index=False))

    # --- CHANGE 2: PATCH-BY-PATCH BREAKDOWN + 4-ROW FIG 3 ---
    p3b_rows = []
    for pid in ["Oxia_P2", "Oxia_P1", "Arcadia_P1", "Meridiani_P1", "Arcadia_P3"]:
        sub_p = df_3b_dense[df_3b_dense["Patch_ID"] == pid]
        n_r = sub_p[sub_p["Planner"] == "Proposed_MultiModal"].shape[0]
        rec = {
            "Patch_ID": pid,
            "GT_Rov": len(patch_data[pid]["it"]["rover_haz_gt"]),
            "Pred_3D": sum(1 for x in patch_data[pid]["insts"] if x["conf"] >= 0.50 and x["haz"]),
            "Routes": n_r,
        }
        for pname, short in [("Binary_Occupancy", "Bin"), ("Geo_Continuous", "Geo"), ("Semantic_2D_Only", "2D"), ("BBox_DEM_Fusion", "BBox"), ("Proposed_MultiModal", "Prop")]:
            sp = sub_p[sub_p["Planner"] == pname]
            sf = sp[sp["Path_Found"]]
            rec[f"{short}_Safe"] = f"{int(sp['Safe_Success'].sum())}/{n_r}"
            rec[f"{short}_Clr"] = round(float(sf["Min_GT_Haz_Clr_m"].mean()), 1) if len(sf) else np.nan
            rec[f"{short}_Det"] = round(float(sf["Detour_Pct"].mean()), 1) if len(sf) else np.nan
        p3b_rows.append(rec)
    df_p3b = pd.DataFrame(p3b_rows)
    df_p3b.to_csv(OUT_DIR / "benchmark_3b_per_patch_breakdown.csv", index=False)
    print("\n" + "=" * 116)
    print("CHANGE 2: BENCHMARK 3B PATCH-BY-PATCH BREAKDOWN (N=45, DENSE REGRADED)")
    print("=" * 116)
    print(df_p3b.to_string(index=False))

    sub_prop = df_3a_dense[df_3a_dense["Planner"] == "Proposed_MultiModal"]
    print("\n--- Benchmark 3A Route Split ---")
    print("  Hazard-bearing routes (>=1 GT RoverHaz):", int(sub_prop["Has_Patch_GT_Haz"].sum()),
          "patches:", sorted(sub_prop[sub_prop["Has_Patch_GT_Haz"]]["Patch_ID"].unique().tolist()))
    print("  Hazard-free routes    ( 0 GT RoverHaz):", int((~sub_prop["Has_Patch_GT_Haz"]).sum()),
          "patches:", sorted(sub_prop[~sub_prop["Has_Patch_GT_Haz"]]["Patch_ID"].unique().tolist()))

    # 4-row Figure 3 with Arcadia_P1 failure row
    showcase = {}
    for target_pid in ("Oxia_P2", "Oxia_P1", "Meridiani_P1", "Arcadia_P1"):
        sub_routes = [r for r in routes_3b if r["Patch_ID"] == target_pid]
        best_r = sub_routes[0]
        if target_pid == "Arcadia_P1":
            best_intr = -1.0
            for r in sub_routes:
                r_df = df_3b_dense[df_3b_dense["Route_ID"] == r["Route_ID"]].set_index("Planner")
                pr_intr = float(r_df.loc["Proposed_MultiModal", "GT_Haz_Intr_m"])
                if pr_intr > best_intr:
                    best_intr, best_r = pr_intr, r
        else:
            best_score = -1e9
            for r in sub_routes:
                r_df = df_3b_dense[df_3b_dense["Route_ID"] == r["Route_ID"]].set_index("Planner")
                gc_intr = float(r_df.loc["Geo_Continuous", "GT_Haz_Intr_m"]) if r_df.loc["Geo_Continuous", "Path_Found"] else 0.0
                pr_safe = bool(r_df.loc["Proposed_MultiModal", "Safe_Success"])
                bb_det = float(r_df.loc["BBox_DEM_Fusion", "Detour_Pct"]) if r_df.loc["BBox_DEM_Fusion", "Path_Found"] else 0.0
                pr_det = float(r_df.loc["Proposed_MultiModal", "Detour_Pct"]) if r_df.loc["Proposed_MultiModal", "Path_Found"] else 0.0
                sc_val = (1000.0 if (pr_safe and gc_intr > 1.0) else 0.0) + gc_intr + 15.0 * max(0.0, bb_det - pr_det)
                if sc_val > best_score:
                    best_score, best_r = sc_val, r

        d = patch_data[target_pid]
        trajs = {}
        for pname in PLANNERS:
            cm = d["costmaps"][pname]
            c_ds = maxpool_cost(cm, DEFAULT_CFG["downsample"])
            G = build_weighted_graph(c_ds, penalty_P=DEFAULT_CFG["penalty_P"])
            pts, _ = plan_route_on_graph(G, c_ds, d["shape"], best_r["start"], best_r["goal"], downsample=DEFAULT_CFG["downsample"])
            sm_yx, _, _ = smooth_and_verify_path(pts, cm)
            trajs[pname] = sm_yx
        r_df = df_3b_dense[df_3b_dense["Route_ID"] == best_r["Route_ID"]].set_index("Planner")
        sub_c = [x for x in d["insts"] if x["conf"] >= DEFAULT_CFG["conf"]]
        showcase[target_pid] = {
            "Route_ID": best_r["Route_ID"], "Region": d["region"],
            "start": best_r["start"], "goal": best_r["goal"],
            "opt_rgb": d["it"]["patch"]["opt_rgb"], "slope_deg": d["slope_deg"],
            "cost_prop": d["costmaps"]["Proposed_MultiModal"],
            "gt_rov_u": d["gt_rov_u"],
            "pred_haz_u": masks_union([x["mask"] for x in sub_c if x["haz"]], d["shape"]),
            "pred_rej_u": masks_union([x["mask"] for x in sub_c if not x["haz"]], d["shape"]),
            "n_gt_rov": len(d["it"]["rover_haz_gt"]),
            "n_pred_haz": sum(1 for x in sub_c if x["haz"]),
            "n_pred_rej": sum(1 for x in sub_c if not x["haz"]),
            "gc_intr_m": float(r_df.loc["Geo_Continuous", "GT_Haz_Intr_m"]),
            "pr_intr_m": float(r_df.loc["Proposed_MultiModal", "GT_Haz_Intr_m"]),
            "bb_det": float(r_df.loc["BBox_DEM_Fusion", "Detour_Pct"]),
            "pr_det": float(r_df.loc["Proposed_MultiModal", "Detour_Pct"]),
            "trajs": trajs,
        }
    make_fig3_4row(showcase)
    print(f"\nCOMPLETE in {time.perf_counter() - t0_all:.1f}s!")


if __name__ == "__main__":
    main()
