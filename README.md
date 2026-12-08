# Dual-Stage Early and Late Multimodal Crater Hazard Mapping and Strategic Path Planning for Martian Rovers

Official reproducibility package for:
> Thavanesh CM, *Dual-Stage Early and Late Multimodal Crater Hazard Mapping and Strategic Path Planning for Martian Rovers Using Co-Registered HiRISE Imagery and Digital Terrain Models*, submitted to *Planetary and Space Science* (Elsevier).

## Repository Contents
- `manifests/test_patches_manifest.csv` & `manifests/hirise_pds_products.csv`: Exact NASA PDS / University of Arizona HiRISE optical and DTM product IDs, coordinate reference systems, ground sample distances, and patch splits across all 9 Martian study regions (4 train/val, 5 held-out test).
- `data/stage1_gt_annotations/`: Independent YOLO-blind Stage 1 ground-truth crater polygons (`*_gt.json`, 321 craters, 29 hazardous, 21 rover-scale 15--200 m) and `gt_summary.csv`.
- `scripts/`: Complete training, zero-snooping perception evaluation, Azimuthal 3D Concavity Gate, 5-planner navigation benchmarks (Benchmarks 3A--3C), single-timer end-to-end wall-clock profiling (Benchmark 3D), and figure generation scripts.
- `results/`: Frozen CSV outputs backing Tables 1--7 and paired McNemar/Wilcoxon tests.
- `figures/`: Final 300-DPI PNG and vector PDF manuscript figures (Figs. 1--6).

## Reproducing the Benchmarks
1. Install dependencies: `pip install -r requirements.txt`
2. Download the public NASA MRO HiRISE DTM (`.IMG`) and orthorectified optical (`.JP2`) products listed in `manifests/hirise_pds_products.csv` from `https://www.uahirise.org/dtm/`.
3. Run the 5-planner non-circular navigation benchmark: `python scripts/stage3_final_multimodal_5planner.py`
4. Run the single-timer end-to-end wall-clock latency benchmark: `python scripts/run_item4_e2e_wallclock.py`
5. Regenerate all manuscript figures: `python scripts/stage4_generate_final_figures.py`
