# Dual-Stage Early and Late Multimodal Crater Hazard Mapping and Strategic Path Planning for Martian Rovers

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24969232.svg)](https://doi.org/10.5281/zenodo.24969232)

Complete reproducibility package for the manuscript submitted to *Planetary and Space Science*.

## Repository Contents
- `weights/multimodal_fromcoco_1024_best.pt`: Frozen 1-tile 1024 px YOLO11s-seg early-fusion multimodal checkpoint (20.6 MB).
- `data/stage1_gt_annotations/`: Independent Stage 1 ground-truth crater polygons and masks across 15 unseen HiRISE patches (5 held-out Martian regions, 321 craters, 21 rover-scale hazards).
- `manifests/`: Exact NASA MRO HiRISE PDS product IDs (`hirise_pds_products.csv`) and test patch coordinates/GSDs (`test_patches_manifest.csv`).
- `scripts/`: Complete self-contained Python pipeline and all local dependencies (zero missing imports).
- `results/`: Frozen CSV outputs including 3D gate component ablation, matched HiRISE optical control, dense cell-by-cell regraded Benchmarks 3A/3B/3C, per-patch 3B breakdown, and directly timed E2E wall-clock timings.
- `figures/`: Publication-ready vector PDF and PNG manuscript figures (`fig1`–`fig6`).

## Setup from a Clean Checkout
```bash
git clone [https://github.com/thavanesh-cm/martian-multimodal-crater-nav.git](https://github.com/thavanesh-cm/martian-multimodal-crater-nav.git)
cd martian-multimodal-crater-nav
pip install -r requirements.txt
```

## Reproducing Benchmarks
1. **Verify clean imports & checkpoint loading (runs offline, no PDS rasters required):**
```bash
PYTHONPATH=scripts python -c "import stage3_final_multimodal_5planner, run_4fixes_experiments; from ultralytics import YOLO; m = YOLO('weights/multimodal_fromcoco_1024_best.pt'); print('Clean checkout OK:', len(m.names), 'class')"
```

2. **Download the NASA PDS HiRISE optical & stereo DTM pairs** listed in `manifests/hirise_pds_products.csv` from the University of Arizona HiRISE DTM portal (`https://www.uahirise.org/dtm/`) into your local workspace.

3. **Run the full 3D gate component ablation, dense cell-by-cell regrade (Benchmarks 3A/3B/3C), per-patch breakdown, and 4-row Figure 3:**
```bash
PYTHONPATH=scripts python scripts/run_4fixes_experiments.py
```

4. **Run the directly timed single-timer end-to-end wall-clock compute profile (Benchmark 3D):**
```bash
PYTHONPATH=scripts python scripts/run_item4_e2e_wallclock.py
```
