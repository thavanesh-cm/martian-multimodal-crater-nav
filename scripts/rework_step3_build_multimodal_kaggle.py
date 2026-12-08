import csv
import json
import random
import re
import shutil
import zipfile
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import Window, bounds as win_bounds, from_bounds
from scipy.ndimage import gaussian_filter
import yaml

import optionB_step2a_build_dataset as step2a
from optionB_step2b_train_and_eval import compute_slope_deg
from optionB_test_hysteresis import azimuthal_3d_metrics
from rework_step2_zero_snooping_eval import locate_weight

# ==============================================================================
# REWORK STEP 3 (LOCAL MAC, ~30-45 SEC):
#   1. Co-registers all 16 disjoint HiRISE training/val patches with their 4 paired
#      1.0 m/px .IMG DTMs in hirise_train_raw/ (handles both UA _A01 & USGS _U01).
#   2. Saves multimodal_alignment_check.png to verify sub-pixel alignment.
#   3. Caches per-patch DEM arrays in hirise_train_dem_cache/ for zero-snooping
#      3D validation calibration later.
#   4. Builds TWO scale-faithful Kaggle datasets inside kaggle_multimodal_v3_bundle.zip:
#        - multimodal/ : RGB = [Optical, DEM_Hillshade, DEM_MultiScale_TPI]
#        - puredem/    : RGB = [DEM_Hillshade, DEM_MultiScale_TPI, DEM_Slope]
# ==============================================================================
RAW_DIR = Path("hirise_train_raw")
DEM_CACHE_DIR = Path("hirise_train_dem_cache")
DEM_CACHE_DIR.mkdir(exist_ok=True)
OUT_ROOT = Path("dataset_multimodal_v3")
ZIP_OUT = Path("kaggle_multimodal_v3_bundle.zip")

FORBIDDEN_TEST_ORBITS = {
    "025801_2185", "009716_1755", "048842_1985", "021747_1780", "037136_1985",
}


def find_orbit_tokens(name: str) -> list[str]:
    return re.findall(r"\d{6}_\d{4}", name)


def match_dtm_for_ortho(ortho_filename: str) -> Path:
    """Auto-match paired HiRISE .IMG DTM in hirise_train_raw/ by orbit ID with leakage guard."""
    ortho_orbits = set(find_orbit_tokens(ortho_filename))
    if not ortho_orbits:
        raise ValueError(f"No HiRISE orbit ID (XXXXXX_XXXX) found in {ortho_filename}")
    if ortho_orbits & FORBIDDEN_TEST_ORBITS:
        raise RuntimeError(f"LEAKAGE BLOCKED: {ortho_filename} matches a held-out test orbit!")

    dtm_files = sorted(
        p for p in RAW_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in {".img", ".tif", ".tiff", ".cub"}
        and ("dtee" in p.name.lower() or "dtm" in p.name.lower() or p.suffix.lower() == ".img")
    )
    for fp in dtm_files:
        dtm_orbits = set(find_orbit_tokens(fp.name))
        if dtm_orbits & FORBIDDEN_TEST_ORBITS:
            continue
        if ortho_orbits & dtm_orbits:
            return fp

    raise FileNotFoundError(
        f"Could not find paired .IMG DTM for '{ortho_filename}' (orbits={ortho_orbits}) in {RAW_DIR.resolve()}. "
        f"Found DTM candidates: {[p.name for p in dtm_files]}"
    )


def extract_aligned_dem_patch(
    ortho_path: Path,
    dtm_path: Path,
    col: int,
    row: int,
    win_w: int,
    win_h: int,
    out_hw: tuple[int, int] = (1000, 1000),
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Read the exact georeferenced DEM footprint matching the optical patch window (handles UA A01 + USGS U01)."""
    H_out, W_out = out_hw
    with rasterio.open(ortho_path) as src_opt:
        win = Window(col, row, win_w, win_h)
        left, bottom, right, top = win_bounds(win, src_opt.transform)
        opt_crs = src_opt.crs
        opt_shape = (src_opt.height, src_opt.width)
        opt_bounds = src_opt.bounds
        opt_dst_transform = rasterio.transform.from_bounds(left, bottom, right, top, W_out, H_out)
        dx = abs((right - left) / float(W_out))
        dy = abs((top - bottom) / float(H_out))

    with rasterio.open(dtm_path) as src_dem:
        nodata = src_dem.nodata
        db = src_dem.bounds
        ox = max(0.0, min(right, db.right) - max(left, db.left))
        oy = max(0.0, min(top, db.top) - max(bottom, db.bottom))
        direct_ov = (ox * oy) / max((right - left) * (top - bottom), 1e-6)

        def _valid_mask(arr: np.ndarray) -> np.ndarray:
            v = np.isfinite(arr) & (arr > -1.5e4) & (arr < 3.0e4)
            if nodata is not None and np.isfinite(nodata):
                v &= ~np.isclose(arr, float(nodata), rtol=1e-4, atol=1e-4)
            return v

        dem = None
        valid = None
        method = ""

        # Method 1: Direct meter-bounds match (handles USGS _U01.IMG & UA _A01.IMG even when WKT strings differ)
        if direct_ov >= 0.50:
            dem_win = from_bounds(left, bottom, right, top, transform=src_dem.transform)
            dem = src_dem.read(
                1, window=dem_win, out_shape=(H_out, W_out),
                boundless=True, fill_value=np.nan, resampling=Resampling.bilinear,
            ).astype(np.float32)
            valid = _valid_mask(dem)
            method = f"direct_bounds(ov={direct_ov:.2f})"

        # Method 2: Formal CRS reprojection fallback
        if valid is None or float(valid.mean()) < 0.50:
            if src_dem.crs is not None and opt_crs is not None:
                try:
                    d_left, d_bottom, d_right, d_top = transform_bounds(opt_crs, src_dem.crs, left, bottom, right, top)
                    dem_win = from_bounds(d_left, d_bottom, d_right, d_top, transform=src_dem.transform)
                    src_arr = src_dem.read(1, window=dem_win, boundless=True, fill_value=np.nan).astype(np.float32)
                    src_tr = src_dem.window_transform(dem_win)
                    dem_r = np.full((H_out, W_out), np.nan, dtype=np.float32)
                    reproject(
                        source=src_arr, destination=dem_r,
                        src_transform=src_tr, src_crs=src_dem.crs,
                        dst_transform=opt_dst_transform, dst_crs=opt_crs,
                        resampling=Resampling.bilinear,
                        src_nodata=nodata, dst_nodata=np.nan,
                    )
                    v_r = _valid_mask(dem_r)
                    if valid is None or float(v_r.mean()) > float(valid.mean()):
                        dem, valid, method = dem_r, v_r, "crs_reproject"
                except Exception as exc:
                    print(f"    [WARN] CRS reproject failed for {dtm_path.name}: {exc}")

        # Method 3: Exact same-grid pixel ratio fallback (if PDS3 header has shifted central meridian)
        if valid is None or float(valid.mean()) < 0.50:
            sx = src_dem.width / float(opt_shape[1])
            sy = src_dem.height / float(opt_shape[0])
            print(
                f"    [DIAG] {dtm_path.name}: opt_bounds={tuple(round(v, 1) for v in opt_bounds)} "
                f"dem_bounds={tuple(round(v, 1) for v in db)} | opt_shape={opt_shape} dem_shape={(src_dem.height, src_dem.width)} | "
                f"nodata={nodata} | opt_crs_eq_dem_crs={src_dem.crs == opt_crs}"
            )
            if abs(sx - sy) / max(sx, sy, 1e-6) < 0.03:
                dem_win = Window(col * sx, row * sy, win_w * sx, win_h * sy)
                dem_g = src_dem.read(
                    1, window=dem_win, out_shape=(H_out, W_out),
                    boundless=True, fill_value=np.nan, resampling=Resampling.bilinear,
                ).astype(np.float32)
                v_g = _valid_mask(dem_g)
                if valid is None or float(v_g.mean()) > float(valid.mean()):
                    dem, valid, method = dem_g, v_g, f"pixel_grid_ratio(sx={sx:.3f},sy={sy:.3f})"

        if dem is None:
            dem = np.zeros((H_out, W_out), dtype=np.float32)
            valid = np.zeros((H_out, W_out), dtype=bool)

        if float(valid.mean()) < 0.90:
            print(f"    [WARN] {dtm_path.name} ({method}): low DEM valid={100*valid.mean():.1f}%! Check bounds/nodata.")
        if not np.all(valid) and np.any(valid):
            dem = dem.copy()
            dem[~valid] = float(np.median(dem[valid]))

    return dem, valid, float(dx), float(dy)


def compute_hillshade_u8(
    z_sm: np.ndarray,
    valid: np.ndarray,
    dx: float,
    dy: float,
    az_deg: float = 270.0,
    alt_deg: float = 35.0,
) -> np.ndarray:
    """Synthetic Lambertian DEM hillshade (uint8, zero albedo/dust interference)."""
    gy, gx = np.gradient(z_sm.astype(np.float64), abs(dy), abs(dx))
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    az = np.radians(az_deg)
    alt = np.radians(alt_deg)
    hs = np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect)
    hs = np.clip(hs, 0.0, 1.0)
    if np.any(valid):
        lo, hi = np.percentile(hs[valid], [1.0, 99.0])
        hs = np.clip((hs - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    u8 = np.round(hs * 255.0).astype(np.uint8)
    u8[~valid] = 128
    return u8


def compute_multiscale_tpi_u8(
    z_sm: np.ndarray,
    valid: np.ndarray,
    dx: float,
    dy: float,
    clip_m: float = 6.0,
) -> np.ndarray:
    """
    Plane-detrended Multi-Scale DEM TPI (0.5 * TPI_15m + 0.5 * TPI_40m):
    Slope-invariant even at patch borders; <128 = concave bowl, >128 = convex rim/ridge.
    """
    H, W = z_sm.shape
    gsd = 0.5 * (abs(dx) + abs(dy))

    ys, xs = np.where(valid)
    z_det = z_sm.astype(np.float64).copy()
    if ys.size >= 50:
        step = max(1, ys.size // 20000)
        ys_s, xs_s = ys[::step], xs[::step]
        A = np.column_stack([xs_s.astype(np.float64), ys_s.astype(np.float64), np.ones(xs_s.size)])
        coef, _, _, _ = np.linalg.lstsq(A, z_det[ys_s, xs_s], rcond=None)
        yy, xx = np.mgrid[0:H, 0:W]
        z_det -= (coef[0] * xx + coef[1] * yy + coef[2])
        if not np.all(valid):
            z_det[~valid] = 0.0

    bg_s = gaussian_filter(z_det, sigma=15.0 / max(gsd, 0.1), mode="nearest")
    bg_l = gaussian_filter(z_det, sigma=40.0 / max(gsd, 0.1), mode="nearest")
    tpi = 0.5 * (z_det - bg_s) + 0.5 * (z_det - bg_l)
    u8 = np.clip((tpi + clip_m) / (2.0 * clip_m) * 255.0, 0.0, 255.0).astype(np.uint8)
    u8[~valid] = 128
    return u8


def compute_slope_u8(slope_deg: np.ndarray, valid: np.ndarray, max_deg: float = 35.0) -> np.ndarray:
    u8 = np.clip(slope_deg / max_deg * 255.0, 0.0, 255.0).astype(np.uint8)
    u8[~valid] = 0
    return u8


def stretch_opt_u8(gray: np.ndarray, use_clahe: bool = False) -> np.ndarray:
    pos = gray[gray > 0]
    if pos.size > 0:
        lo, hi = np.percentile(pos, [1.0, 99.0])
        u8 = np.clip((gray.astype(np.float32) - lo) / max(hi - lo, 1e-6) * 255.0, 0, 255).astype(np.uint8)
    else:
        u8 = gray.copy()
    if use_clahe:
        u8 = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(u8)
    return u8


def build_multimodal_bgr(
    opt_gray_u8: np.ndarray,
    z_sm: np.ndarray,
    valid: np.ndarray,
    dx: float,
    dy: float,
    az_deg: float = 270.0,
    use_clahe: bool = False,
) -> np.ndarray:
    """
    Shared canonical builder for Early-Fusion Multimodal YOLO11s-seg (OpenCV BGR order):
    Saved PNG & YOLO.predict() both map to RGB = [Optical, DEM_Hillshade, DEM_TPI].
    """
    r_opt = stretch_opt_u8(opt_gray_u8, use_clahe=use_clahe)
    g_hs = compute_hillshade_u8(z_sm, valid, dx, dy, az_deg=az_deg, alt_deg=35.0)
    b_tpi = compute_multiscale_tpi_u8(z_sm, valid, dx, dy, clip_m=6.0)
    return cv2.merge([b_tpi, g_hs, r_opt])


def build_puredem_bgr(
    z_sm: np.ndarray,
    slope_deg: np.ndarray,
    valid: np.ndarray,
    dx: float,
    dy: float,
    az_deg: float = 270.0,
) -> np.ndarray:
    """
    Shared canonical builder for Zero-Optical Pure-DEM Neural Baseline (OpenCV BGR order):
    Saved PNG & YOLO.predict() both map to RGB = [DEM_Hillshade, DEM_TPI, DEM_Slope].
    """
    r_hs = compute_hillshade_u8(z_sm, valid, dx, dy, az_deg=az_deg, alt_deg=35.0)
    g_tpi = compute_multiscale_tpi_u8(z_sm, valid, dx, dy, clip_m=6.0)
    b_slp = compute_slope_u8(slope_deg, valid, max_deg=35.0)
    return cv2.merge([b_slp, g_tpi, r_hs])


def save_alignment_check(sample_items: list[dict], out_png: Path):
    """Visual verification: Optical | DEM Hillshade | Multi-Scale TPI | Multimodal RGB + Cyan GT Rims."""
    chosen = sample_items[:4]
    fig, axes = plt.subplots(len(chosen), 4, figsize=(16.0, 4.0 * len(chosen)), dpi=150)
    if len(chosen) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_i, item in enumerate(chosen):
        mm_rgb = cv2.cvtColor(item["mm_bgr_270"], cv2.COLOR_BGR2RGB)
        opt_u8, hs_u8, tpi_u8 = mm_rgb[:, :, 0], mm_rgb[:, :, 1], mm_rgb[:, :, 2]
        polys = item["polys"]

        panels = [
            (opt_u8, "gray", "Ch0: Optical Grayscale"),
            (hs_u8, "gray", "Ch1: DEM Hillshade (270 deg)"),
            (tpi_u8, "gray", "Ch2: Multi-Scale TPI (Dark=Bowl)"),
            (mm_rgb, None, "Early-Fusion RGB + GT Polygons"),
        ]
        for col_i, (im, cmap, title) in enumerate(panels):
            ax = axes[row_i, col_i]
            if cmap:
                ax.imshow(im, cmap=cmap, vmin=0, vmax=255)
            else:
                ax.imshow(im)
            for poly in polys:
                arr = np.asarray(poly, dtype=np.float32)
                if len(arr) >= 3:
                    closed = np.vstack([arr, arr[0]])
                    ax.plot(closed[:, 0], closed[:, 1], color="#00FFFF", lw=1.0, alpha=0.85)
            if row_i == 0:
                ax.set_title(title, fontsize=10.0, fontweight="bold")
            if col_i == 0:
                ax.set_ylabel(
                    f"{item['pid']}\n({item['n_craters']} GT, {item['n_haz']} 3D-Haz)\nDEM valid={item['valid_pct']:.1f}%",
                    fontsize=9.0, fontweight="bold"
                )
            ax.set_xticks([]); ax.set_yticks([])

    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"\nSaved alignment sanity check -> {out_png.resolve()}")


def main():
    print("=" * 108)
    print("REWORK STEP 3: CO-REGISTERING 16 HiRISE PATCHES WITH 4 PAIRED .IMG DTMs + BUILDING KAGGLE MULTIMODAL BUNDLE")
    print("=" * 108)

    with open(step2a.MANIFEST_CSV, newline="") as f:
        rows = list(csv.DictReader(f))

    if OUT_ROOT.exists():
        shutil.rmtree(OUT_ROOT)
    for ds_name in ("multimodal", "puredem"):
        for sp in ("train", "val"):
            (OUT_ROOT / ds_name / sp / "images").mkdir(parents=True, exist_ok=True)
            (OUT_ROOT / ds_name / sp / "labels").mkdir(parents=True, exist_ok=True)

    mm_pos_tr, mm_bg_tr, mm_val = [], [], []
    dm_pos_tr, dm_bg_tr, dm_val = [], [], []
    align_samples = []

    tot_tr_crat = tot_tr_haz = tot_va_crat = tot_va_haz = 0

    for r in rows:
        pid, reg = r["Patch_ID"], r["Region"]
        if any(tok in pid.lower() or tok in reg.lower() for tok in step2a.FORBIDDEN_TEST_TOKENS):
            raise RuntimeError(f"LEAKAGE BLOCKED: {pid} ({reg})")

        ortho_path = RAW_DIR / r["Source_File"]
        dtm_path = match_dtm_for_ortho(r["Source_File"])

        opt_gray = cv2.imread(r["PNG_Path"], cv2.IMREAD_GRAYSCALE)
        if opt_gray is None:
            raise FileNotFoundError(r["PNG_Path"])
        H, W = opt_gray.shape

        dem, valid, dx, dy = extract_aligned_dem_patch(
            ortho_path, dtm_path,
            int(r["Col"]), int(r["Row"]), int(r["Win_W_px"]), int(r["Win_H_px"]),
            out_hw=(H, W),
        )
        valid_pct = 100.0 * float(valid.mean())
        z_sm, slope_deg = compute_slope_deg(dem, valid, dx, dy, sigma_m=2.0)

        polys = json.loads((step2a.ANN_DIR / f"{pid}_ann.json").read_text()).get("polygons_xy", [])
        full_masks = []
        n_haz_patch = 0
        for poly in polys:
            if len(poly) >= 3:
                m = step2a.poly_to_binary_mask(poly, H, W)
                a = float(m.sum())
                if a >= 50.0:
                    full_masks.append((m, a))
                    met = azimuthal_3d_metrics(m.astype(bool), z_sm, slope_deg, valid, dx, dy)
                    d_eq = 2.0 * np.sqrt(a / np.pi) * 0.5 * (dx + dy)
                    if met["haz"] and 15.0 <= d_eq <= 200.0:
                        n_haz_patch += 1

        is_train = pid not in step2a.HIRISE_VAL_PATCHES
        if is_train:
            tot_tr_crat += len(full_masks); tot_tr_haz += n_haz_patch
        else:
            tot_va_crat += len(full_masks); tot_va_haz += n_haz_patch

        print(
            f"  [{'TRAIN' if is_train else 'VAL  '}] {pid:11s} ({reg:16s}) <-> {dtm_path.name:36s} | "
            f"valid={valid_pct:5.1f}% | GT={len(full_masks):3d} | 3D-RoverHaz={n_haz_patch:2d}"
        )

        np.savez_compressed(
            DEM_CACHE_DIR / f"{pid}_dem.npz",
            opt_gray=opt_gray, dem=dem, z_sm=z_sm, slope_deg=slope_deg,
            valid=valid, dx=np.float32(dx), dy=np.float32(dy),
        )

        mm_270 = build_multimodal_bgr(opt_gray, z_sm, valid, dx, dy, az_deg=270.0, use_clahe=False)
        if pid in {"Gusev_T1", "Holden_T1", "Elysium_T1", "Gusev_T2"}:
            align_samples.append({
                "pid": pid, "mm_bgr_270": mm_270, "polys": polys,
                "n_craters": len(full_masks), "n_haz": n_haz_patch, "valid_pct": valid_pct,
            })

        if not is_train:
            dm_270 = build_puredem_bgr(z_sm, slope_deg, valid, dx, dy, az_deg=270.0)
            y_lines = step2a.extract_tile_yolo_labels(full_masks, 0, 0, W, H)
            mm_val.append((f"{pid}_full", mm_270, y_lines))
            dm_val.append((f"{pid}_full", dm_270, y_lines))
            continue

        # Training: 4-azimuth hillshade invariance (0, 90, 180, 270 deg) + scale-faithful 800x800 crops
        az_views = [
            ("az270", 270.0, False),
            ("az090",  90.0, False),
            ("az000",   0.0, True),
            ("az180", 180.0, False),
        ]
        for tag_az, az_deg, use_cl in az_views:
            mm_full = build_multimodal_bgr(opt_gray, z_sm, valid, dx, dy, az_deg=az_deg, use_clahe=use_cl)
            dm_full = build_puredem_bgr(z_sm, slope_deg, valid, dx, dy, az_deg=az_deg)
            y_full = step2a.extract_tile_yolo_labels(full_masks, 0, 0, W, H)
            stem = f"{pid}_full_{tag_az}"
            (mm_pos_tr if y_full else mm_bg_tr).append((stem, mm_full, y_full))
            (dm_pos_tr if y_full else dm_bg_tr).append((stem, dm_full, y_full))

        if len(full_masks) >= 10:
            crop_specs = [
                ("c00",   0,   0, 800, 800, 270.0, False),
                ("c01", 200,   0, 800, 800,  90.0, False),
                ("c10",   0, 200, 800, 800, 180.0, False),
                ("c11", 200, 200, 800, 800,   0.0, True),
                ("ctr", 100, 100, 800, 800, 270.0, True),
            ]
            for ctag, x0, y0, tw, th, az_deg, use_cl in crop_specs:
                mm_full = build_multimodal_bgr(opt_gray, z_sm, valid, dx, dy, az_deg=az_deg, use_clahe=use_cl)
                dm_full = build_puredem_bgr(z_sm, slope_deg, valid, dx, dy, az_deg=az_deg)
                y_crop = step2a.extract_tile_yolo_labels(full_masks, x0, y0, tw, th)
                stem = f"{pid}_{ctag}"
                (mm_pos_tr if y_crop else mm_bg_tr).append((stem, mm_full[y0:y0 + th, x0:x0 + tw], y_crop))
                (dm_pos_tr if y_crop else dm_bg_tr).append((stem, dm_full[y0:y0 + th, x0:x0 + tw], y_crop))

    rng = random.Random(42)
    idx_bg = list(range(len(mm_bg_tr)))
    rng.shuffle(idx_bg)
    max_bg = max(6, int(round(0.20 * len(mm_pos_tr))))
    keep_bg_idx = idx_bg[:max_bg]

    mm_bg_kept = [mm_bg_tr[i] for i in keep_bg_idx]
    dm_bg_kept = [dm_bg_tr[i] for i in keep_bg_idx]

    def write_ds(ds_name: str, tr_items: list, va_items: list):
        n_tr_p = n_va_p = 0
        for stem, bgr, lines in tr_items:
            cv2.imwrite(str(OUT_ROOT / ds_name / "train" / "images" / f"{stem}.png"), bgr)
            (OUT_ROOT / ds_name / "train" / "labels" / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            n_tr_p += len(lines)
        for stem, bgr, lines in va_items:
            cv2.imwrite(str(OUT_ROOT / ds_name / "val" / "images" / f"{stem}.png"), bgr)
            (OUT_ROOT / ds_name / "val" / "labels" / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            n_va_p += len(lines)
        yml = {"train": "train/images", "val": "val/images", "names": {0: "crater"}}
        with open(OUT_ROOT / ds_name / "data.yaml", "w") as f:
            yaml.safe_dump(yml, f, sort_keys=False)
        return len(tr_items), n_tr_p, len(va_items), n_va_p

    mm_tr_n, mm_tr_p, mm_va_n, mm_va_p = write_ds("multimodal", mm_pos_tr + mm_bg_kept, mm_val)
    dm_tr_n, dm_tr_p, dm_va_n, dm_va_p = write_ds("puredem", dm_pos_tr + dm_bg_kept, dm_val)

    save_alignment_check(align_samples, DEM_CACHE_DIR / "multimodal_alignment_check.png")

    optv2_pt = locate_weight("optionB_v2_fromcoco_best.pt", required=True)
    shutil.copy2(optv2_pt, OUT_ROOT / "optionB_v2_fromcoco_best.pt")

    print("\nPackaging zip bundle for Kaggle T4 x2 upload...")
    if ZIP_OUT.exists():
        ZIP_OUT.unlink()
    with zipfile.ZipFile(ZIP_OUT, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fp in sorted(OUT_ROOT.rglob("*")):
            if fp.is_file():
                zf.write(fp, arcname=fp.relative_to(OUT_ROOT))

    size_mb = ZIP_OUT.stat().st_size / (1024 * 1024)
    print("\n" + "=" * 108)
    print(f"KAGGLE MULTIMODAL BUNDLE READY -> {ZIP_OUT.resolve()} ({size_mb:.1f} MB)")
    print(f"  RAW 16 PATCHES : Train={tot_tr_crat} GT ({tot_tr_haz} 3D-RoverHaz) | Val={tot_va_crat} GT ({tot_va_haz} 3D-RoverHaz)")
    print(f"  MULTIMODAL DS  : train={mm_tr_n} imgs ({mm_tr_p} polys, {len(mm_bg_kept)} hard-neg) | val={mm_va_n} imgs ({mm_va_p} polys)")
    print(f"  PURE-DEM DS    : train={dm_tr_n} imgs ({dm_tr_p} polys, {len(dm_bg_kept)} hard-neg) | val={dm_va_n} imgs ({dm_va_p} polys)")
    print(f"  ALIGN CHECK    : {(DEM_CACHE_DIR / 'multimodal_alignment_check.png').resolve()}")
    print("=" * 108)


if __name__ == "__main__":
    main()
