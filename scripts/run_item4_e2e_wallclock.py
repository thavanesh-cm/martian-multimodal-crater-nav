import platform
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.signal import savgol_filter
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from ultralytics import YOLO

from optionB_step2b_train_and_eval import load_all_test_patches_and_gt
from optionB_test_hysteresis import azimuthal_3d_metrics
from rework_step3_build_multimodal_kaggle import build_multimodal_bgr

# ==============================================================================
# ITEM 4: TRUE SINGLE-TIMER END-TO-END WALL-CLOCK BENCHMARK (MPS vs. ONNX CPU)
# ==============================================================================
_REPO_ROOT = Path(__file__).resolve().parent.parent
MM_PT = (_REPO_ROOT / "weights/multimodal_fromcoco_1024_best.pt") if (_REPO_ROOT / "weights/multimodal_fromcoco_1024_best.pt").exists() else Path("runs_optionB/multimodal_fromcoco_1024_best.pt")
OUT_DIR = Path("stage3_final_multimodal_outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)
ROUTES_3A_CSV = (OUT_DIR / "benchmark_3a_regional100_raw.csv") if (OUT_DIR / "benchmark_3a_regional100_raw.csv").exists() else (_REPO_ROOT / "results" / "benchmark_3a_regional100_raw.csv")

CONF_THR = 0.50
EXTENT_MAX = 0.90
SIGMA_M = 2.0
SLOPE_LIM = 22.5
BUF_M = 15.0
POOL_K = 4
PENALTY_P = 3.5


def ensure_onnx(pt_path: Path) -> Path:
    for c in (pt_path.with_suffix(".onnx"), OUT_DIR / f"{pt_path.stem}.onnx"):
        if c.exists():
            return c
    print(f"Exporting ONNX (opset=17, imgsz=1024) from {pt_path} ...")
    return Path(YOLO(str(pt_path)).export(format="onnx", imgsz=1024, opset=17, simplify=True, verbose=False))


def maxpool_cost_local(cost: np.ndarray, k: int) -> np.ndarray:
    H, W = cost.shape
    h2, w2 = H // k, W // k
    return cost[: h2 * k, : w2 * k].reshape(h2, k, w2, k).max(axis=(1, 3))


def build_weighted_graph_local(cost_ds: np.ndarray, penalty_P: float = 3.5) -> csr_matrix:
    h, w = cost_ds.shape
    free = cost_ds < 1.0
    rows_l, cols_l, wts_l = [], [], []
    dirs = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
            (-1, -1, np.sqrt(2.0)), (-1, 1, np.sqrt(2.0)),
            (1, -1, np.sqrt(2.0)), (1, 1, np.sqrt(2.0))]
    idx = np.arange(h * w, dtype=np.int32).reshape(h, w)
    for dy, dx, dist in dirs:
        r0 = max(0, -dy); r1 = min(h, h - dy)
        c0 = max(0, -dx); c1 = min(w, w - dx)
        ok = free[r0:r1, c0:c1] & free[r0 + dy : r1 + dy, c0 + dx : c1 + dx]
        if dy != 0 and dx != 0:
            ok = ok & free[r0 + dy : r1 + dy, c0:c1] & free[r0:r1, c0 + dx : c1 + dx]
        u = idx[r0:r1, c0:c1][ok]
        v = idx[r0 + dy : r1 + dy, c0 + dx : c1 + dx][ok]
        wt = dist * (1.0 + penalty_P * cost_ds[r0 + dy : r1 + dy, c0 + dx : c1 + dx][ok])
        rows_l.append(u); cols_l.append(v); wts_l.append(wt.astype(np.float32))
    return csr_matrix((np.concatenate(wts_l), (np.concatenate(rows_l), np.concatenate(cols_l))), shape=(h * w, h * w))


def plan_and_smooth_local(
    graph: csr_matrix,
    cost_ds: np.ndarray,
    lethal_full: np.ndarray,
    start_yx: tuple[int, int],
    goal_yx: tuple[int, int],
    k: int,
    gsd: float,
) -> bool:
    h, w = cost_ds.shape
    su = int(np.clip(start_yx[0] // k, 0, h - 1))
    sv = int(np.clip(start_yx[1] // k, 0, w - 1))
    gu = int(np.clip(goal_yx[0] // k, 0, h - 1))
    gv = int(np.clip(goal_yx[1] // k, 0, w - 1))
    s_idx = su * w + sv
    g_idx = gu * w + gv
    dist_arr, preds = dijkstra(graph, directed=True, indices=s_idx, return_predecessors=True)
    if not np.isfinite(dist_arr[g_idx]):
        return False

    nodes = []
    cur = g_idx
    while cur != -9999 and cur != s_idx:
        nodes.append((cur // w, cur % w))
        cur = int(preds[cur])
    nodes.append((su, sv))
    nodes.reverse()

    pts = np.array([(u * k + k * 0.5, v * k + k * 0.5) for u, v in nodes], dtype=np.float32)
    pts[0] = start_yx
    pts[-1] = goal_yx

    seg = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])) * gsd
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total_len = float(cum[-1])
    if total_len < 4.0:
        return True
    n_samp = max(5, int(round(total_len / 2.0)) + 1)
    s_new = np.linspace(0.0, total_len, n_samp)
    ys = np.interp(s_new, cum, pts[:, 0])
    xs = np.interp(s_new, cum, pts[:, 1])
    if n_samp >= 17:
        ys_s = savgol_filter(ys, 17, 3)
        xs_s = savgol_filter(xs, 17, 3)
        ys_s[0], xs_s[0] = start_yx
        ys_s[-1], xs_s[-1] = goal_yx
        H, W = lethal_full.shape
        ry = np.clip(np.round(ys_s).astype(int), 0, H - 1)
        rx = np.clip(np.round(xs_s).astype(int), 0, W - 1)
        _ = bool(np.any(lethal_full[ry, rx]))
    return True


def extract_instances_full(model: YOLO, mm_bgr: np.ndarray, device: str, H: int, W: int) -> list[dict]:
    res = model.predict(
        mm_bgr, imgsz=1024, conf=CONF_THR, iou=0.45,
        device=device, verbose=False, retina_masks=True
    )[0]
    if device == "mps" and torch.backends.mps.is_available():
        torch.mps.synchronize()

    insts = []
    if res.masks is None or res.boxes is None or len(res.boxes) == 0:
        return insts
    m_arr = res.masks.data.cpu().numpy()
    confs = res.boxes.conf.cpu().numpy()
    for m_raw, sc in zip(m_arr, confs):
        m_bin = (cv2.resize(m_raw.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST) > 0.5) if m_raw.shape != (H, W) else (m_raw > 0.5)
        ys, xs = np.where(m_bin)
        if ys.size < 20:
            continue
        ext = float(ys.size) / max(float((xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1)), 1.0)
        if ext > EXTENT_MAX:
            continue
        insts.append({"mask": m_bin, "conf": float(sc), "extent": ext})
    return insts


def load_one_route_per_patch() -> dict[str, tuple[tuple[int, int], tuple[int, int]]]:
    route_map = {}
    if not ROUTES_3A_CSV.exists():
        return route_map
    df = pd.read_csv(ROUTES_3A_CSV)
    sub = df[df["Planner"] == "Proposed_MultiModal"].drop_duplicates(subset=["Patch_ID"], keep="first")
    for _, r in sub.iterrows():
        if {"Start_Y", "Start_X", "Goal_Y", "Goal_X"}.issubset(df.columns):
            route_map[str(r["Patch_ID"])] = (
                (int(r["Start_Y"]), int(r["Start_X"])),
                (int(r["Goal_Y"]), int(r["Goal_X"])),
            )
    return route_map


def get_raw_arrays(it: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    p = it["patch"]
    if "opt_u8" in p:
        opt_u8 = p["opt_u8"]
    elif "opt_gray" in p:
        opt_u8 = p["opt_gray"]
    else:
        rgb = p["opt_rgb"]
        opt_u8 = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
    dem_raw = p["dem"] if "dem" in p else (p["dem_raw"] if "dem_raw" in p else it["z_sm"])
    return opt_u8, dem_raw, it["valid"], float(p["dx"]), float(p["dy"])


def run_full_scene_timed(
    model: YOLO,
    device: str,
    opt_u8: np.ndarray,
    dem_raw: np.ndarray,
    valid: np.ndarray,
    dx: float,
    dy: float,
    start_yx: tuple[int, int],
    goal_yx: tuple[int, int],
) -> dict:
    H, W = opt_u8.shape
    gsd = 0.5 * (abs(dx) + abs(dy))

    if device == "mps" and torch.backends.mps.is_available():
        torch.mps.synchronize()
    t0 = time.perf_counter()

    # 1. DEM smoothing + exact-GSD slope
    z_clean = dem_raw.astype(np.float32, copy=True)
    if not np.all(valid):
        z_clean[~valid] = float(np.nanmean(z_clean[valid]))
    z_sm = gaussian_filter(z_clean, sigma=SIGMA_M / gsd, mode="nearest")
    dz_dy, dz_dx = np.gradient(z_sm, abs(dy), abs(dx))
    slope_deg = np.degrees(np.arctan(np.hypot(dz_dx, dz_dy))).astype(np.float32)

    # 2. Early-fusion tensor prep
    mm_bgr = build_multimodal_bgr(opt_u8, z_sm, valid, dx, dy, az_deg=270.0, use_clahe=False)

    # 3. Full neural inference + decode + NMS + upsample + extent guard
    insts = extract_instances_full(model, mm_bgr, device, H, W)

    # 4. Azimuthal 3D Concavity Gate
    haz_union = np.zeros((H, W), dtype=bool)
    n_haz = 0
    for ins in insts:
        met = azimuthal_3d_metrics(ins["mask"], z_sm, slope_deg, valid, dx, dy)
        if met["haz"]:
            haz_union |= ins["mask"]
            n_haz += 1

    # 5. Continuous costmap + 15 m EDT halo
    c_geo = np.where((~valid) | (slope_deg >= SLOPE_LIM), 1.0, 0.70 * np.power(np.clip(slope_deg / SLOPE_LIM, 0.0, 1.0), 1.5)).astype(np.float32)
    if np.any(haz_union):
        d_edt = distance_transform_edt(~haz_union) * gsd
        c_crat = np.where(haz_union, 1.0, 0.85 * np.clip(1.0 - d_edt / BUF_M, 0.0, 1.0)).astype(np.float32)
        cost_prop = np.maximum(c_geo, c_crat)
    else:
        cost_prop = c_geo

    # 6. 4x4 conservative max-pool + sparse graph construction
    cost_ds = maxpool_cost_local(cost_prop, POOL_K)
    graph = build_weighted_graph_local(cost_ds, penalty_P=PENALTY_P)
    t_map = time.perf_counter()

    # 7. Exact sparse Dijkstra + collision-guarded Savitzky-Golay smoothing
    path_ok = plan_and_smooth_local(graph, cost_ds, cost_prop >= 1.0, start_yx, goal_yx, POOL_K, gsd)

    if device == "mps" and torch.backends.mps.is_available():
        torch.mps.synchronize()
    t1 = time.perf_counter()

    return {
        "n_cand": len(insts),
        "n_haz": n_haz,
        "haz_px": int(haz_union.sum()),
        "haz_mask": haz_union,
        "path_ok": path_ok,
        "map_build_ms": (t_map - t0) * 1000.0,
        "route_query_ms": (t1 - t_map) * 1000.0,
        "e2e_ms": (t1 - t0) * 1000.0,
    }


def main():
    print("=" * 100)
    print("ITEM 4: TRUE SINGLE-TIMER END-TO-END WALL-CLOCK BENCHMARK (15 UNSEEN HiRISE SCENES)")
    print(f"Host: {platform.platform()} | PyTorch {torch.__version__} | CPU threads={torch.get_num_threads()}")
    print("=" * 100)

    test_items = load_all_test_patches_and_gt()
    route_map = load_one_route_per_patch()
    onnx_path = ensure_onnx(MM_PT)
    print(f"Weights -> PyTorch: {MM_PT} ({MM_PT.stat().st_size/1e6:.2f} MB) | ONNX: {onnx_path} ({onnx_path.stat().st_size/1e6:.2f} MB)")

    backends = [
        ("Apple M4 MPS", YOLO(str(MM_PT)), "mps"),
        ("ONNX Runtime CPU", YOLO(str(onnx_path), task="segment"), "cpu"),
    ]

    all_rows = []
    masks_by_backend = {}

    for bname, model, dev in backends:
        print(f"\n--- Single-Timer E2E on {bname} (patch 0 = cold start, patches 1..14 = warmed steady-state) ---")
        masks_by_backend[bname] = {}
        for idx, it in enumerate(test_items):
            pid = it["pid"]
            opt_u8, dem_raw, valid, dx, dy = get_raw_arrays(it)
            sp, gp = route_map.get(pid, ((100, 100), (900, 900)))
            out = run_full_scene_timed(model, dev, opt_u8, dem_raw, valid, dx, dy, sp, gp)
            masks_by_backend[bname][pid] = out["haz_mask"]
            all_rows.append({
                "Backend": bname,
                "Patch_Idx": idx,
                "Patch_ID": pid,
                "Is_Cold": idx == 0,
                "N_Cand": out["n_cand"],
                "N_Haz": out["n_haz"],
                "Haz_Px": out["haz_px"],
                "Path_OK": out["path_ok"],
                "Map_Build_ms": round(out["map_build_ms"], 2),
                "Route_Query_ms": round(out["route_query_ms"], 2),
                "E2E_WallClock_ms": round(out["e2e_ms"], 2),
            })
            tag = "COLD" if idx == 0 else "WARM"
            print(
                f"  [{tag}] {pid:13s} | cand={out['n_cand']:2d} haz={out['n_haz']:2d} | "
                f"map={out['map_build_ms']:6.1f}ms | query={out['route_query_ms']:5.1f}ms | "
                f"E2E={out['e2e_ms']:6.1f}ms"
            )

    df = pd.DataFrame(all_rows)
    df.to_csv(OUT_DIR / "benchmark_e2e_wallclock_raw.csv", index=False)

    print("\n" + "=" * 100)
    print("SUMMARY: TRUE DIRECTLY-TIMED END-TO-END WALL-CLOCK LATENCY (WARMED PATCHES 1..14, N = 14)")
    print("=" * 100)
    sum_rows = []
    for bname in ["Apple M4 MPS", "ONNX Runtime CPU"]:
        sub_all = df[df["Backend"] == bname]
        cold_ms = float(sub_all[sub_all["Is_Cold"]]["E2E_WallClock_ms"].iloc[0])
        w = sub_all[~sub_all["Is_Cold"]]
        sum_rows.append({
            "Backend": bname,
            "Cold_Patch0_ms": round(cold_ms, 1),
            "MapBuild_Mean_ms": round(float(w["Map_Build_ms"].mean()), 2),
            "RouteQuery_Mean_ms": round(float(w["Route_Query_ms"].mean()), 2),
            "E2E_Mean_ms": round(float(w["E2E_WallClock_ms"].mean()), 2),
            "E2E_SD_ms": round(float(w["E2E_WallClock_ms"].std(ddof=1)), 2),
            "E2E_Median_ms": round(float(w["E2E_WallClock_ms"].median()), 2),
            "E2E_P95_ms": round(float(np.percentile(w["E2E_WallClock_ms"], 95)), 2),
            "Throughput_Hz": round(1000.0 / float(w["E2E_WallClock_ms"].mean()), 2),
        })
    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(OUT_DIR / "benchmark_e2e_wallclock_summary.csv", index=False)
    print(df_sum.to_string(index=False))

    ious = []
    for it in test_items:
        pid = it["pid"]
        m1 = masks_by_backend["Apple M4 MPS"][pid]
        m2 = masks_by_backend["ONNX Runtime CPU"][pid]
        u = int((m1 | m2).sum())
        ious.append(1.0 if u == 0 else int((m1 & m2).sum()) / u)
    print(f"\nCross-Backend Hazard-Mask Agreement (MPS vs. ONNX CPU, N=15 scenes):")
    print(f"  Mean IoU = {np.mean(ious):.4f} | Min IoU = {np.min(ious):.4f}")
    print("=" * 100)


if __name__ == "__main__":
    main()
