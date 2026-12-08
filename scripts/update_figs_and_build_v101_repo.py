import ast
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(".").resolve()
OUT_DIR = ROOT / "stage3_final_multimodal_outputs"
FIG_DIR = ROOT / "paper_figures_final_multimodal"
REPO = ROOT / "github_reproducibility_repo"

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42


def update_fig4_dense():
    """Regenerate Figure 4 from dense cell-by-cell regraded Benchmark 3A & 3B summaries."""
    s3a = pd.read_csv(OUT_DIR / "benchmark_3a_dense_summary.csv").set_index("Planner")
    s3b = pd.read_csv(OUT_DIR / "benchmark_3b_dense_summary.csv").set_index("Planner")
    order = [
        ("Binary_Occupancy", "Binary\nOcc."),
        ("Geo_Continuous", "Geo\nCont."),
        ("Semantic_2D_Only", "Semantic\n2D-Only"),
        ("BBox_DEM_Fusion", "BBox+\nDEM"),
        ("Proposed_MultiModal", "Proposed\nDual"),
    ]
    labels = [x[1] for x in order]
    keys = [x[0] for x in order]
    x = np.arange(len(keys))
    w = 0.36

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.8), dpi=300)
    specs = [
        (axes[0, 0], "Safe_%", "Safe Arrival Rate (%)", "(a) Mission Safe Success (%) — 3A vs. 3B (Dense Regraded)", 115, "{:.1f}%"),
        (axes[0, 1], "Intr_%", "GT Crater Intrusion Rate (%)", "(b) Independent GT Hazardous Crater Intrusion (%)", 36, "{:.1f}%"),
        (axes[1, 0], "PkSlp", "Mean Peak Traversed Slope (°)", "(c) Mean Peak Slope (°) (vs 2D: $p < 10^{-12}$)", 30, "{:.1f}°"),
        (axes[1, 1], "Det_%", "Mean Detour Overhead (%)", "(d) Detour Overhead (%) (vs BBox 3B: $p = 0.037$)", 24, "{:.1f}%"),
    ]
    for ax, col, ylab, title, ymax, fmt in specs:
        v3a = [float(s3a.loc[k, col]) for k in keys]
        v3b = [float(s3b.loc[k, col]) for k in keys]
        b1 = ax.bar(x - w / 2, v3a, w, label="Benchmark 3A (Regional, N=100)", color="#2E86C1", edgecolor="#1B2631", lw=0.9)
        b2 = ax.bar(x + w / 2, v3b, w, label="Benchmark 3B (Crater Stress, N=45)", color="#27AE60", edgecolor="#1B2631", lw=0.9)
        for bars in (b1, b2):
            for rect in bars:
                val = rect.get_height()
                ax.text(rect.get_x() + rect.get_width() / 2, val + ymax * 0.015, fmt.format(val),
                        ha="center", va="bottom", fontsize=7.6, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.4, fontweight="bold")
        ax.set_ylim(0, ymax)
        ax.set_ylabel(ylab, fontsize=8.8, fontweight="bold")
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.grid(axis="y", ls="--", alpha=0.45)
        ax.legend(loc="upper right", fontsize=7.6, frameon=True)

    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig4_ablation_3a_and_3b_comparison.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Updated Figure 4 (dense 3A/3B numbers) -> fig4_ablation_3a_and_3b_comparison.pdf")


def update_fig5_dense():
    """Regenerate Figure 5 with dense 3B clearance (21.81 vs 18.89 m, p=0.0036) & compute profile."""
    s3b = pd.read_csv(OUT_DIR / "benchmark_3b_dense_summary.csv").set_index("Planner")
    order = [
        ("Binary_Occupancy", "Binary\nOcc.", "#85929E"),
        ("Geo_Continuous", "Geo\nCont.", "#E67E22"),
        ("Semantic_2D_Only", "Semantic\n2D-Only", "#C0392B"),
        ("BBox_DEM_Fusion", "BBox+\nDEM", "#2E86C1"),
        ("Proposed_MultiModal", "Proposed\nDual", "#27AE60"),
    ]
    labels = [x[1] for x in order]
    vals = [float(s3b.loc[x[0], "Clr_Haz_m"]) for x in order]
    cols = [x[2] for x in order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 4.9), dpi=300)
    x = np.arange(len(order))
    bars = ax1.bar(x, vals, width=0.56, color=cols, edgecolor="#1B2631", lw=1.0)
    for rect, v in zip(bars, vals):
        ax1.text(rect.get_x() + rect.get_width() / 2, v + 0.55, f"{v:.2f} m",
                 ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    gain = vals[4] - vals[1]
    ax1.annotate(
        f"vs. Geo-Cont:\n+{gain:.2f} m (p = 0.0036)",
        xy=(4, vals[4]), xytext=(2.15, 25.3),
        fontsize=8.2, fontweight="bold", color="#145A32",
        bbox=dict(boxstyle="round,pad=0.35", fc="#EAFAF1", ec="#27AE60", lw=1.2),
        arrowprops=dict(arrowstyle="-|>", color="#145A32", lw=1.4),
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5, fontweight="bold")
    ax1.set_ylim(0, 29.5)
    ax1.set_ylabel("Mean Min Clearance to GT Hazardous Crater (m)", fontsize=8.8, fontweight="bold")
    ax1.set_title("(a) Crater-Field Safety Clearance (Benchmark 3B, N = 45, Dense)", fontsize=9.6, fontweight="bold")
    ax1.grid(axis="y", ls="--", alpha=0.45)

    hw_labels = [
        "1-Tile Multimodal\nApple M4 MPS",
        "1-Tile Multimodal\nPyTorch CPU",
        "1-Tile Multimodal\nONNX CPU",
        "5-Tile Optical Ref.\nApple M4 MPS",
        "5-Tile Optical Ref.\nONNX CPU",
    ]
    hw_ms = [55.84, 232.78, 370.42, 357.9, 1884.7]
    hw_cols = ["#27AE60", "#2E86C1", "#2E86C1", "#95A5A6", "#95A5A6"]
    y = np.arange(len(hw_labels))
    ax2.barh(y, hw_ms, height=0.55, color=hw_cols, edgecolor="#1B2631", lw=1.0)
    for yi, ms in zip(y, hw_ms):
        ax2.text(ms + 32, yi, f"{ms:.1f} ms", va="center", ha="left", fontsize=8.3, fontweight="bold")
    ax2.set_yticks(y)
    ax2.set_yticklabels(hw_labels, fontsize=8.3, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(0, 2300)
    ax2.set_xlabel("Isolated Neural Inference Latency per 1 km² Scene (ms)", fontsize=8.8, fontweight="bold")
    ax2.set_title("(b) Multi-Backend Compute Profile (1-Tile Multimodal vs. 5-Tile Ref.)", fontsize=9.6, fontweight="bold")
    ax2.grid(axis="x", ls="--", alpha=0.45)

    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig5_clearance_and_compute_profile.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Updated Figure 5 (dense 3B clearance 21.81 vs 18.89 m) -> fig5_clearance_and_compute_profile.pdf")


def update_fig6_dense():
    """Regenerate Figure 6 from dense Benchmark 3C sensitivity sweeps."""
    df = pd.read_csv(OUT_DIR / "benchmark_3c_dense_sensitivity.csv")
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.6), dpi=300)
    panels = [
        (axes[0, 0], "conf", "Confidence Threshold ($c$)", "(a) Detector Confidence Sweep (Frozen Val = 0.50)", "Det_%", "Mean Detour Overhead (%)", 18),
        (axes[0, 1], "penalty_P", "Terrain Cost Multiplier ($P$)", "(b) Terrain Penalty Multiplier Sweep (Default = 3.5)", "Det_%", "Mean Detour Overhead (%)", 21),
        (axes[1, 0], "downsample", "Conservative MaxPool Factor ($k$)", "(c) Grid Downsampling Factor Sweep (Default = 4×)", "ms", "Mean Search Latency (ms)", 170),
        (axes[1, 1], "sigma_m", "DEM Gaussian Smoothing ($\\sigma$, m)", "(d) DEM Smoothing Scale Sweep (Default = 2.0 m)", "Det_%", "Mean Detour Overhead (%)", 18),
    ]
    for ax, param, xlab, title, rcol, rlab, rmax in panels:
        sub = df[df["Param"] == param].sort_values("Value")
        xv = sub["Value"].to_numpy()
        l1 = ax.plot(xv, sub["Safe_%"], "-o", color="#27AE60", lw=2.0, label="Safe Success (%)")
        l2 = ax.plot(xv, sub["Intr_%"], "--s", color="#E67E22", lw=1.8, label="GT Crater Intr. (%)")
        l3 = ax.plot(xv, sub["Tip_%"], ":^", color="#C0392B", lw=1.8, label="Slope Exceed. (%)")
        ax.set_ylim(-5, 108)
        ax.set_xticks(xv)
        ax.set_xlabel(xlab, fontsize=8.6, fontweight="bold")
        ax.set_ylabel("Mission Outcome Rate (%)", fontsize=8.6, fontweight="bold")
        ax.set_title(title, fontsize=9.4, fontweight="bold")
        ax.grid(True, ls="--", alpha=0.45)

        axr = ax.twinx()
        l4 = axr.plot(xv, sub[rcol], "-.D", color="#2471A3", lw=1.8, label="Search Time (ms)" if rcol == "ms" else "Mean Detour (%)")
        axr.set_ylim(0, rmax)
        axr.set_ylabel(rlab, fontsize=8.6, fontweight="bold", color="#2471A3")
        lines = l1 + l2 + l3 + l4
        ax.legend(lines, [l.get_label() for l in lines], loc="center right", fontsize=7.5, frameon=True)

    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig6_sensitivity_sweeps_fixed_gt.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Updated Figure 6 (dense 3C sweeps) -> fig6_sensitivity_sweeps_fixed_gt.pdf")


def build_and_verify_clean_repo():
    """Bundle ALL recursive script deps, dense CSVs, updated figs, trained weights, and verify from fresh checkout."""
    scripts_dir = REPO / "scripts"
    results_dir = REPO / "results"
    figs_dir = REPO / "figures"
    weights_dir = REPO / "weights"
    for d in (scripts_dir, results_dir, figs_dir, weights_dir):
        d.mkdir(parents=True, exist_ok=True)

    seed_scripts = [
        "stage1_annotate_hirise_gt.py",
        "optionB_step2b_train_and_eval.py",
        "optionB_test_hysteresis.py",
        "rework_step3_build_multimodal_kaggle.py",
        "rework_step4_multimodal_zero_snooping_eval.py",
        "stage3_final_multimodal_5planner.py",
        "stage4_generate_final_figures.py",
        "polish_fig3.py",
        "run_item1b_eval_matched_optical.py",
        "run_item4_e2e_wallclock.py",
        "run_4fixes_experiments.py",
        "update_figs_and_build_v101_repo.py",
    ]
    root_py = {p.stem: p for p in ROOT.glob("*.py")}
    queue = [Path(s).stem for s in seed_scripts if (ROOT / s).exists()]
    seen = set(queue)
    while queue:
        mod = queue.pop(0)
        src = root_py[mod]
        tree = ast.parse(src.read_text())
        for n in ast.walk(tree):
            names = []
            if isinstance(n, ast.Import):
                names = [a.name.split(".")[0] for a in n.names]
            elif isinstance(n, ast.ImportFrom) and n.module:
                names = [n.module.split(".")[0]]
            for nm in names:
                if nm in root_py and nm not in seen:
                    seen.add(nm)
                    queue.append(nm)

    for mod in sorted(seen):
        shutil.copy2(root_py[mod], scripts_dir / f"{mod}.py")
    print(f"Copied {len(seen)} complete scripts (zero missing local deps) -> {scripts_dir}")

    w_mod = scripts_dir / "rework_step4_multimodal_zero_snooping_eval.py"
    if w_mod.exists():
        txt = w_mod.read_text()
        if "weights" not in txt and "def locate_weight(" in txt:
            target = "def locate_weight(filename: str, required: bool = False)"
            if target in txt:
                idx = txt.index(target)
                nl = txt.index("\n", idx)
                inject = (
                    "\n    repo_w = Path(__file__).resolve().parent.parent / 'weights' / filename\n"
                    "    if repo_w.exists():\n"
                    "        return repo_w\n"
                    "    cwd_w = Path('weights') / filename\n"
                    "    if cwd_w.exists():\n"
                    "        return cwd_w\n"
                )
                txt = txt[:nl] + inject + txt[nl:]
                w_mod.write_text(txt)
                print("Patched locate_weight() in repo to auto-discover weights/<checkpoint>.pt")

    ckpt_src = ROOT / "runs_optionB" / "multimodal_fromcoco_1024_best.pt"
    if ckpt_src.exists():
        shutil.copy2(ckpt_src, weights_dir / ckpt_src.name)
        sz_mb = (weights_dir / ckpt_src.name).stat().st_size / (1024 * 1024)
        print(f"Copied trained checkpoint ({sz_mb:.2f} MB) -> weights/{ckpt_src.name}")
    else:
        print(f"WARNING: checkpoint not found at {ckpt_src}")

    for fp in FIG_DIR.glob("fig*.*"):
        if fp.suffix in (".pdf", ".png"):
            shutil.copy2(fp, figs_dir / fp.name)
    for csv_p in OUT_DIR.glob("*.csv"):
        shutil.copy2(csv_p, results_dir / csv_p.name)
    print(f"Synced updated figures -> {figs_dir} and CSVs -> {results_dir}")

    (REPO / ".gitignore").write_text(
        "__pycache__/\n*.pyc\n.DS_Store\n*.IMG\n*.JP2\n*.tif\n*.onnx\n"
        "*.pt\n!weights/multimodal_fromcoco_1024_best.pt\n"
    )

    (REPO / "README.md").write_text(
        "# Dual-Stage Early and Late Multimodal Crater Hazard Mapping and Strategic Path Planning for Martian Rovers\n\n"
        "[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24969232.svg)](https://doi.org/10.5281/zenodo.24969232)\n\n"
        "Complete reproducibility package for the manuscript submitted to *Planetary and Space Science*.\n\n"
        "## Repository Contents\n"
        "- `weights/multimodal_fromcoco_1024_best.pt`: Frozen 1-tile 1024 px YOLO11s-seg early-fusion multimodal checkpoint (20.6 MB).\n"
        "- `data/stage1_gt_annotations/`: Independent Stage 1 ground-truth crater polygons and masks across 15 unseen HiRISE patches (5 held-out Martian regions, 321 craters, 21 rover-scale hazards).\n"
        "- `manifests/`: Exact NASA MRO HiRISE PDS product IDs (`hirise_pds_products.csv`) and test patch coordinates/GSDs (`test_patches_manifest.csv`).\n"
        "- `scripts/`: Complete self-contained Python pipeline and all local dependencies (zero missing imports).\n"
        "- `results/`: Frozen CSV outputs including 3D gate component ablation, matched HiRISE optical control, dense cell-by-cell regraded Benchmarks 3A/3B/3C, per-patch 3B breakdown, and directly timed E2E wall-clock timings.\n"
        "- `figures/`: Publication-ready vector PDF and PNG manuscript figures (`fig1`–`fig6`).\n\n"
        "## Setup from a Clean Checkout\n"
        "```bash\n"
        "git clone [https://github.com/thavanesh-cm/martian-multimodal-crater-nav.git](https://github.com/thavanesh-cm/martian-multimodal-crater-nav.git)\n"
        "cd martian-multimodal-crater-nav\n"
        "pip install -r requirements.txt\n"
        "```\n\n"
        "## Reproducing Benchmarks\n"
        "1. **Verify clean imports & checkpoint loading (runs offline, no PDS rasters required):**\n"
        "```bash\n"
        "PYTHONPATH=scripts python -c \"import stage3_final_multimodal_5planner, run_4fixes_experiments; from ultralytics import YOLO; m = YOLO('weights/multimodal_fromcoco_1024_best.pt'); print('Clean checkout OK:', len(m.names), 'class')\"\n"
        "```\n\n"
        "2. **Download the NASA PDS HiRISE optical & stereo DTM pairs** listed in `manifests/hirise_pds_products.csv` from the University of Arizona HiRISE DTM portal (`https://www.uahirise.org/dtm/`) into your local workspace.\n\n"
        "3. **Run the full 3D gate component ablation, dense cell-by-cell regrade (Benchmarks 3A/3B/3C), per-patch breakdown, and 4-row Figure 3:**\n"
        "```bash\n"
        "PYTHONPATH=scripts python scripts/run_4fixes_experiments.py\n"
        "```\n\n"
        "4. **Run the directly timed single-timer end-to-end wall-clock compute profile (Benchmark 3D):**\n"
        "```bash\n"
        "PYTHONPATH=scripts python scripts/run_item4_e2e_wallclock.py\n"
        "```\n"
    )

    print("\n" + "=" * 96)
    print("RUNNING AUTOMATED CLEAN-CHECKOUT VERIFICATION IN ISOLATED TEMP DIRECTORY")
    print("=" * 96)
    with tempfile.TemporaryDirectory(prefix="pss_clean_checkout_") as tmp:
        tmp_repo = Path(tmp) / "repo"
        shutil.copytree(REPO, tmp_repo, ignore=shutil.ignore_patterns(".git", "__pycache__"))

        repo_mods = {p.stem for p in (tmp_repo / "scripts").glob("*.py")}
        missing_deps = []
        for p in sorted((tmp_repo / "scripts").glob("*.py")):
            t = ast.parse(p.read_text())
            for n in ast.walk(t):
                names = []
                if isinstance(n, ast.Import):
                    names = [a.name.split(".")[0] for a in n.names]
                elif isinstance(n, ast.ImportFrom) and n.module:
                    names = [n.module.split(".")[0]]
                for nm in names:
                    if nm in root_py and nm not in repo_mods:
                        missing_deps.append((p.name, nm))
        assert not missing_deps, f"Missing deps in clean checkout: {missing_deps}"
        print(f"  [PASS] AST dependency audit: 0 missing local imports across {len(repo_mods)} scripts.")

        env = dict(os.environ)
        env["PYTHONPATH"] = str(tmp_repo / "scripts")
        for p in sorted((tmp_repo / "scripts").glob("*.py")):
            subprocess.run([sys.executable, "-m", "py_compile", str(p)], cwd=tmp_repo, env=env, check=True)
        print(f"  [PASS] py_compile succeeded for all {len(repo_mods)} scripts.")

        cmd = (
            "import stage3_final_multimodal_5planner as s3, run_4fixes_experiments as r4, "
            "run_item4_e2e_wallclock as rwc; "
            "from rework_step4_multimodal_zero_snooping_eval import locate_weight; "
            "w = locate_weight('multimodal_fromcoco_1024_best.pt', required=True); "
            "from ultralytics import YOLO; m = YOLO(str(w)); "
            "print('  [PASS] Runtime import + checkpoint load OK ->', w.name, '| classes:', m.names)"
        )
        res = subprocess.run([sys.executable, "-c", cmd], cwd=tmp_repo, env=env, check=True, capture_output=True, text=True)
        print(res.stdout.strip())

    print("=" * 96)
    print("CLEAN CHECKOUT VERIFICATION PASSED 100%! Ready to commit & push v1.0.1 to GitHub/Zenodo.")
    print("=" * 96)


if __name__ == "__main__":
    update_fig4_dense()
    update_fig5_dense()
    update_fig6_dense()
    build_and_verify_clean_repo()
