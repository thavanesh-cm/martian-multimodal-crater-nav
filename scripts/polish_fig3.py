import pickle
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

S3_DIR = Path("stage3_final_multimodal_outputs")
OUT_FIG = Path("paper_figures_final_multimodal")
OUT_FIG.mkdir(parents=True, exist_ok=True)


def main():
    with open(S3_DIR / "stage3_showcase_cache.pkl", "rb") as f:
        showcase = pickle.load(f)

    pids = [p for p in ("Oxia_P2", "Oxia_P1", "Meridiani_P1") if p in showcase]
    fig, axes = plt.subplots(len(pids), 3, figsize=(15.5, 5.1 * len(pids)), dpi=300)
    if len(pids) == 1:
        axes = np.expand_dims(axes, axis=0)

    styles = [
        ("Binary_Occupancy",    "#FFFFFF", "--", 2.0, "Binary Occ."),
        ("Geo_Continuous",      "#FF3B30", "-",  2.3, "Geo-Cont."),
        ("Semantic_2D_Only",    "#FF4DFF", ":",  2.2, "2D-Semantic"),
        ("BBox_DEM_Fusion",     "#FFE600", "--", 2.2, "BBox+DEM"),
        ("Proposed_MultiModal", "#00F5FF", "-",  2.9, "Proposed"),
    ]

    for row_i, pid in enumerate(pids):
        sc = showcase[pid]
        vis = sc["opt_rgb"].copy().astype(np.uint8)

        # 1. Green fill: YOLO detections rejected as benign/shallow by Azimuthal 3D Gate
        if np.any(sc["pred_rej_u"]):
            ov = vis.copy()
            ov[sc["pred_rej_u"]] = (40, 220, 90)
            vis = cv2.addWeighted(ov, 0.35, vis, 0.65, 0)

        # 2. Red fill + outline: YOLO detections confirmed as physically hazardous by 3D Gate
        if np.any(sc["pred_haz_u"]):
            ov = vis.copy()
            ov[sc["pred_haz_u"]] = (230, 50, 50)
            vis = cv2.addWeighted(ov, 0.48, vis, 0.52, 0)
            cnts, _ = cv2.findContours(sc["pred_haz_u"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, cnts, -1, (255, 70, 70), 2)

        # 3. Solid Cyan outline: Independent Stage 1 GT Rover-Scale Hazardous Craters (15-200 m)
        if np.any(sc["gt_rov_u"]):
            cnts, _ = cv2.findContours(sc["gt_rov_u"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, cnts, -1, (0, 245, 255), 2)

        ax0 = axes[row_i, 0]
        ax0.imshow(vis)
        ax0.set_title(
            f"{sc['Region']} ({pid}) — Route {sc['Route_ID']}\n"
            f"YOLO+3D Hazards ({sc['n_pred_haz']}) | 3D-Rejected Benign ({sc['n_pred_rej']})",
            fontsize=9.3, fontweight="bold"
        )
        ax0.axis("off")

        if row_i == 0:
            c1_handles = [
                mpatches.Patch(facecolor=(0.90, 0.20, 0.20, 0.65), edgecolor="#FF4646", lw=1.2, label="YOLO + 3D Hazard"),
                mpatches.Patch(facecolor=(0.16, 0.86, 0.35, 0.55), edgecolor="none", label="YOLO (3D-Rejected)"),
                mlines.Line2D([], [], color="#00F5FF", lw=2.0, label="GT Rover-Scale (15–200 m)"),
            ]
            ax0.legend(
                handles=c1_handles, loc="lower left",
                facecolor="#111111", framealpha=0.82, labelcolor="white", fontsize=7.6
            )

        # Column 1: Physical DEM Slope
        ax1 = axes[row_i, 1]
        im1 = ax1.imshow(sc["slope_deg"], cmap="inferno", vmin=0, vmax=30)
        ax1.set_title("Physical DEM Slope (°)", fontsize=9.5, fontweight="bold")
        ax1.axis("off")
        cb1 = fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.03)
        cb1.set_label("Slope (°)", fontsize=8.2)

        # Column 2: Fused Costmap + 5 Planners
        ax2 = axes[row_i, 2]
        im2 = ax2.imshow(sc["cost_prop"], cmap="viridis", vmin=0.0, vmax=1.0)
        for pname, col, ls, lw, lbl in styles:
            pts = sc["trajs"].get(pname)
            if pts is not None and len(pts) >= 2:
                ax2.plot(pts[:, 1], pts[:, 0], color=col, linestyle=ls, linewidth=lw, label=lbl)
        sp, gp = sc["start"], sc["goal"]
        ax2.scatter([sp[1]], [sp[0]], c="#2ECC71", s=65, edgecolors="black", lw=1.0, zorder=10, label="Start")
        ax2.scatter([gp[1]], [gp[0]], c="#E74C3C", s=65, edgecolors="black", lw=1.0, zorder=10, label="Goal")
        ax2.set_title(
            f"Fused Costmap + 5 Planners\n"
            f"(Geo-Cont Intr={sc['gc_intr_m']:.1f}m vs Prop={sc['pr_intr_m']:.1f}m | BBox Det={sc['bb_det']:.1f}% vs {sc['pr_det']:.1f}%)",
            fontsize=8.6, fontweight="bold"
        )
        ax2.axis("off")
        cb2 = fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.03)
        cb2.set_label("Cost Index", fontsize=8.2)
        if row_i == 0:
            ax2.legend(loc="lower right", facecolor="#111111", framealpha=0.84, labelcolor="white", fontsize=7.4, ncol=2)

    plt.tight_layout()
    fig.savefig(OUT_FIG / "fig3_multiregion_qualitative_showcase.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_FIG / "fig3_multiregion_qualitative_showcase.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Clean Figure 3 (no dashed macro lines) saved -> paper_figures_final_multimodal/fig3_multiregion_qualitative_showcase.png")


if __name__ == "__main__":
    main()
