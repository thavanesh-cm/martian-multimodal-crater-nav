import argparse
import csv
import json
import random
import shutil
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import yaml

# ==============================================================================
# OPTION B — STEP B2a: BUILD LEAK-FREE UNIFIED DATASET (ROBOFLOW + 4-REGION HiRISE)
# - Strictly geographically disjoint from the 5 held-out test regions:
#   (Arcadia Planitia, Gale Crater, Jezero Crater, Meridiani Planum, Oxia Planum)
# - Patch-level train/val split (12 train / 4 val, 1 val patch per region) ->
#   ZERO overlapping-tile leakage between train and val.
# - Untouched Roboflow unseen test split (57 imgs) preserved for fair comparison.
# ==============================================================================
MANIFEST_CSV = (Path(__file__).resolve().parent.parent / "manifests" / "test_patches_manifest.csv" if (Path(__file__).resolve().parent.parent / "manifests" / "test_patches_manifest.csv").exists() else Path("hirise_train_patches/train_patches_manifest.csv"))
ANN_DIR = Path("hirise_train_annotations")
OUT_DATASET = Path("dataset_optionB_unified")

# Patch-disjoint validation holdout (1 patch per region -> 93 craters in val, 291 in train)
HIRISE_VAL_PATCHES = {"Elysium_T3", "Gusev_T2", "Holden_T3", "Arabia_T2"}
FORBIDDEN_TEST_TOKENS = ("arcadia", "gale", "jezero", "meridiani", "oxia")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def resolve_split_dirs(yml_path: Path, cfg: dict, split_key: str) -> tuple[Path | None, Path | None]:
    """Support both Roboflow (train/images) and Ultralytics (images/train) layouts via data.yaml."""
    raw_val = cfg.get(split_key)
    if not raw_val and split_key == "val":
        raw_val = cfg.get("valid")
    if not raw_val:
        return None, None

    base = Path(str(cfg["path"])) if "path" in cfg and Path(str(cfg["path"])).is_absolute() else yml_path.parent
    img_dir = Path(str(raw_val))
    if not img_dir.is_absolute():
        img_dir = (base / img_dir).resolve()
    if not img_dir.exists():
        alt = (yml_path.parent / str(raw_val)).resolve()
        if alt.exists():
            img_dir = alt
        else:
            return None, None

    parts = list(img_dir.parts)
    lbl_dir = None
    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx] == "images":
            cand = Path(*parts[:idx], "labels", *parts[idx + 1:])
            if cand.exists():
                lbl_dir = cand
                break
    if lbl_dir is None:
        cand = img_dir.parent / "labels"
        if cand.exists():
            lbl_dir = cand
    return img_dir, lbl_dir


def find_roboflow_yaml(user_dir: str | None) -> tuple[Path, dict]:
    """Locate the existing unified Roboflow YOLO-seg dataset (272 train / 57 val / 57 test)."""
    if user_dir:
        p = Path(user_dir)
        yml = p if p.is_file() else (p / "data.yaml")
        if yml.exists():
            return yml, yaml.safe_load(yml.read_text())
        raise FileNotFoundError(f"No data.yaml found at: {yml.resolve()}")

    candidates = []
    for yml in sorted(Path(".").rglob("*.yaml")):
        if OUT_DATASET.name in yml.parts or any(p.startswith("runs") for p in yml.parts):
            continue
        try:
            cfg = yaml.safe_load(yml.read_text())
        except Exception:
            continue
        if not isinstance(cfg, dict) or "train" not in cfg:
            continue
        tr_i, _ = resolve_split_dirs(yml, cfg, "train")
        va_i, _ = resolve_split_dirs(yml, cfg, "val")
        te_i, _ = resolve_split_dirs(yml, cfg, "test")
        if not (tr_i and va_i and te_i):
            continue
        n_tr = sum(1 for f in tr_i.iterdir() if f.suffix.lower() in IMG_EXTS)
        n_va = sum(1 for f in va_i.iterdir() if f.suffix.lower() in IMG_EXTS)
        n_te = sum(1 for f in te_i.iterdir() if f.suffix.lower() in IMG_EXTS)
        if n_tr >= 100 and n_va >= 20 and n_te >= 20:
            dist = abs(n_tr - 272) + abs(n_va - 57) + abs(n_te - 57)
            candidates.append((dist, yml, cfg, n_tr, n_va, n_te))

    if not candidates:
        raise FileNotFoundError(
            "Could not auto-locate your unified Roboflow YOLO dataset (data.yaml with train/val/test). "
            "Re-run with: python optionB_step2a_build_dataset.py --roboflow-dir <PATH_TO_ROBOFLOW_FOLDER>"
        )
    candidates.sort(key=lambda x: x[0])
    _, best_yml, best_cfg, n_tr, n_va, n_te = candidates[0]
    print(f"Auto-detected Roboflow dataset: {best_yml.resolve()} (train={n_tr}, val={n_va}, test={n_te})")
    return best_yml, best_cfg


def copy_roboflow_split(yml_path: Path, cfg: dict, split_key: str) -> tuple[int, int]:
    src_img_dir, src_lbl_dir = resolve_split_dirs(yml_path, cfg, split_key)
    if src_img_dir is None or src_lbl_dir is None:
        raise FileNotFoundError(f"Could not resolve {split_key} images/labels from {yml_path}")

    dst_img_dir = OUT_DATASET / split_key / "images"
    dst_lbl_dir = OUT_DATASET / split_key / "labels"
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)

    n_imgs, n_polys = 0, 0
    for img_path in sorted(src_img_dir.iterdir()):
        if img_path.suffix.lower() not in IMG_EXTS:
            continue
        shutil.copy2(img_path, dst_img_dir / f"rf_{img_path.name}")
        src_lbl = src_lbl_dir / f"{img_path.stem}.txt"
        dst_lbl = dst_lbl_dir / f"rf_{img_path.stem}.txt"
        if src_lbl.exists():
            fixed = []
            for ln in src_lbl.read_text().splitlines():
                parts = ln.strip().split()
                if len(parts) >= 7:
                    parts[0] = "0"
                    fixed.append(" ".join(parts))
            dst_lbl.write_text("\n".join(fixed) + ("\n" if fixed else ""))
            n_polys += len(fixed)
        else:
            dst_lbl.write_text("")
        n_imgs += 1
    return n_imgs, n_polys


def poly_to_binary_mask(poly_xy: list, h: int, w: int) -> np.ndarray:
    pts = np.round(np.asarray(poly_xy, dtype=np.float32)).astype(np.int32)
    pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
    m = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(m, [pts], 1)
    return m


def extract_tile_yolo_labels(
    full_masks: list[tuple[np.ndarray, float]],
    x0: int, y0: int, tw: int, th: int,
    min_vis_ratio: float = 0.45,
    min_area_px: float = 55.0,
) -> list[str]:
    """Slice crater masks into tile [x0:x0+tw, y0:y0+th] and emit exact normalized YOLO-seg polygons."""
    lines = []
    for mask, orig_area in full_masks:
        sub = mask[y0:y0 + th, x0:x0 + tw]
        sub_area = float(sub.sum())
        if sub_area < min_area_px or (sub_area / max(orig_area, 1.0)) < min_vis_ratio:
            continue

        cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        cnt = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(cnt) < min_area_px:
            continue
        eps = 0.004 * cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, eps, True)
        if len(approx) < 3:
            approx = cnt
        if len(approx) < 3:
            continue

        pts = approx.reshape(-1, 2).astype(np.float32)
        coords = [f"{float(np.clip(px / tw, 0.0, 1.0)):.6f} {float(np.clip(py / th, 0.0, 1.0)):.6f}" for px, py in pts]
        lines.append("0 " + " ".join(coords))
    return lines


def get_tile_specs(is_train: bool, n_craters: int) -> list[tuple[str, int, int, int, int, bool]]:
    """Multi-scale tile pyramid aligned with 5-tile inference (1x full + 2x2 overlapping 560x560)."""
    specs = [
        ("full",   0,   0, 1000, 1000, False),
        ("q00",    0,   0,  560,  560, False),
        ("q01",  440,   0,  560,  560, False),
        ("q10",    0, 440,  560,  560, False),
        ("q11",  440, 440,  560,  560, False),
    ]
    if is_train and n_craters >= 15:
        specs.extend([
            ("ctr560", 220, 220,  560,  560, False),
            ("m00",      0,   0,  720,  720, False),
            ("m01",    280,   0,  720,  720, False),
            ("m10",      0, 280,  720,  720, False),
            ("m11",    280, 280,  720,  720, False),
            ("clahe",    0,   0, 1000, 1000, True),
        ])
    return specs


def save_sanity_grid(sample_pairs: list[tuple[Path, Path]], out_png: Path):
    if not sample_pairs:
        return
    chosen = sample_pairs[:8]
    fig, axes = plt.subplots(2, 4, figsize=(15.0, 7.6), dpi=150)
    for ax, (im_p, lb_p) in zip(axes.ravel(), chosen):
        im_rgb = cv2.cvtColor(cv2.imread(str(im_p)), cv2.COLOR_BGR2RGB)
        H, W = im_rgb.shape[:2]
        n_p = 0
        if lb_p.exists():
            for ln in lb_p.read_text().splitlines():
                parts = ln.strip().split()
                if len(parts) < 7:
                    continue
                vals = np.array([float(v) for v in parts[1:]], dtype=np.float32).reshape(-1, 2)
                vals[:, 0] *= W
                vals[:, 1] *= H
                cv2.polylines(im_rgb, [np.round(vals).astype(np.int32)], True, (0, 255, 255), 2)
                n_p += 1
        ax.imshow(im_rgb)
        ax.set_title(f"{im_p.stem}\n({W}x{H}, {n_p} polys)", fontsize=8.5, fontweight="bold")
        ax.axis("off")
    for ax in axes.ravel()[len(chosen):]:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"Saved visual label sanity check -> {out_png.resolve()}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--roboflow-dir", type=str, default=None, help="Path to unified Roboflow YOLO dataset")
    args = parser.parse_args()

    print("=" * 96)
    print("OPTION B — STEP B2a: BUILDING UNIFIED LEAK-FREE DATASET (ROBOFLOW + 4-REGION HiRISE)")
    print("=" * 96)

    rf_yml, rf_cfg = find_roboflow_yaml(args.roboflow_dir)

    if OUT_DATASET.exists():
        shutil.rmtree(OUT_DATASET)
    for sp in ("train", "val", "test"):
        (OUT_DATASET / sp / "images").mkdir(parents=True, exist_ok=True)
        (OUT_DATASET / sp / "labels").mkdir(parents=True, exist_ok=True)

    # 1. Copy untouched Roboflow splits
    rf_tr_i, rf_tr_p = copy_roboflow_split(rf_yml, rf_cfg, "train")
    rf_va_i, rf_va_p = copy_roboflow_split(rf_yml, rf_cfg, "val")
    rf_te_i, rf_te_p = copy_roboflow_split(rf_yml, rf_cfg, "test")
    print(f"Copied Roboflow -> train: {rf_tr_i} imgs ({rf_tr_p} polys) | val: {rf_va_i} ({rf_va_p}) | test: {rf_te_i} ({rf_te_p} UNTOUCHED)")

    # 2. Slice and add geographically disjoint 4-region HiRISE patches
    with open(MANIFEST_CSV, newline="") as f:
        rows = list(csv.DictReader(f))

    pos_train_tiles, bg_train_tiles, val_tiles = [], [], []
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))

    for r in rows:
        pid, reg = r["Patch_ID"], r["Region"]
        if any(tok in pid.lower() or tok in reg.lower() for tok in FORBIDDEN_TEST_TOKENS):
            raise RuntimeError(f"LEAKAGE BLOCKED: {pid} ({reg}) matches a held-out test region!")

        ann_path = ANN_DIR / f"{pid}_ann.json"
        if not ann_path.exists():
            raise FileNotFoundError(f"Missing annotation JSON for {pid}: {ann_path}")

        polys = json.loads(ann_path.read_text()).get("polygons_xy", [])
        gray = cv2.imread(r["PNG_Path"], cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(r["PNG_Path"])
        gray_clahe = clahe.apply(gray)
        H, W = gray.shape

        full_masks = []
        for poly in polys:
            if len(poly) >= 3:
                m = poly_to_binary_mask(poly, H, W)
                a = float(m.sum())
                if a >= 50.0:
                    full_masks.append((m, a))

        is_train = pid not in HIRISE_VAL_PATCHES
        for suffix, x0, y0, tw, th, use_clahe in get_tile_specs(is_train=is_train, n_craters=len(full_masks)):
            src_img = gray_clahe if use_clahe else gray
            crop_rgb = cv2.cvtColor(src_img[y0:y0 + th, x0:x0 + tw], cv2.COLOR_GRAY2BGR)
            yolo_lines = extract_tile_yolo_labels(full_masks, x0, y0, tw, th)
            item = (f"hr_{pid}_{suffix}", crop_rgb, yolo_lines)
            if is_train:
                (pos_train_tiles if yolo_lines else bg_train_tiles).append(item)
            else:
                val_tiles.append(item)

    # Cap pure-background HiRISE train tiles at ~22% of positive HiRISE train tiles
    rng = random.Random(42)
    rng.shuffle(bg_train_tiles)
    max_bg = max(12, int(round(0.22 * len(pos_train_tiles))))
    kept_bg = bg_train_tiles[:max_bg]

    def write_tiles(tile_list: list, split_name: str) -> tuple[int, int, list]:
        n_i, n_p, pairs = 0, 0, []
        for stem, bgr, lines in tile_list:
            im_p = OUT_DATASET / split_name / "images" / f"{stem}.png"
            lb_p = OUT_DATASET / split_name / "labels" / f"{stem}.txt"
            cv2.imwrite(str(im_p), bgr)
            lb_p.write_text("\n".join(lines) + ("\n" if lines else ""))
            n_i += 1
            n_p += len(lines)
            if lines:
                pairs.append((im_p, lb_p))
        return n_i, n_p, pairs

    hr_tr_pos_i, hr_tr_pos_p, pos_pairs = write_tiles(pos_train_tiles, "train")
    hr_tr_bg_i, _, _ = write_tiles(kept_bg, "train")
    hr_va_i, hr_va_p, _ = write_tiles(val_tiles, "val")

    data_yaml = {
        "path": str(OUT_DATASET.resolve()),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "names": {0: "crater"},
    }
    with open(OUT_DATASET / "data.yaml", "w") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False)

    rng.shuffle(pos_pairs)
    save_sanity_grid(pos_pairs, OUT_DATASET / "sanity_check_tiles.png")

    tot_tr_i = rf_tr_i + hr_tr_pos_i + hr_tr_bg_i
    tot_tr_p = rf_tr_p + hr_tr_pos_p
    tot_va_i = rf_va_i + hr_va_i
    tot_va_p = rf_va_p + hr_va_p

    print("\n" + "=" * 96)
    print("UNIFIED OPTION B DATASET READY ->", OUT_DATASET.resolve())
    print(f"  TRAIN : {tot_tr_i:4d} imgs ({tot_tr_p:4d} crater polys) = {rf_tr_i} Roboflow + {hr_tr_pos_i} HiRISE pos + {hr_tr_bg_i} HiRISE hard-neg")
    print(f"  VAL   : {tot_va_i:4d} imgs ({tot_va_p:4d} crater polys) = {rf_va_i} Roboflow + {hr_va_i} HiRISE (4 patch-disjoint regions)")
    print(f"  TEST  : {rf_te_i:4d} imgs ({rf_te_p:4d} crater polys) = Roboflow UNTOUCHED (+ 15 held-out HiRISE test patches kept separate!)")
    print(f"  YAML  : {(OUT_DATASET / 'data.yaml').resolve()}")
    print("=" * 96)


if __name__ == "__main__":
    main()
