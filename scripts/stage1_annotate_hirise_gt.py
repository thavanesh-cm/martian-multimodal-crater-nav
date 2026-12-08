import argparse
import csv
import json
from pathlib import Path

import cv2
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.widgets import Button
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

from phase3_navigation_engine import PATCHES_CSV, load_hirise_patch

# ==============================================================================
# STAGE 1 (v2): CLICKABLE, HIGH-VISIBILITY HiRISE GROUND-TRUTH CRATER ANNOTATOR
# ==============================================================================
for k in [
    "keymap.save", "keymap.quit", "keymap.pan", "keymap.zoom",
    "keymap.back", "keymap.forward", "keymap.home", "keymap.grid",
    "keymap.xscale", "keymap.yscale", "keymap.fullscreen", "keymap.copy",
]:
    if k in mpl.rcParams:
        mpl.rcParams[k] = []

_REPO_GT = Path(__file__).resolve().parent.parent / "data" / "stage1_gt_annotations"
GT_DIR = _REPO_GT if _REPO_GT.exists() else Path("hirise_gt_annotations")
GT_DIR.mkdir(exist_ok=True)

# Objective physical thresholds (slope-invariant plane-detrended bowl depth + rim slope)
HAZ_RIM_SLOPE_DEG = 18.0
HAZ_DEPTH_M = 2.5
HAZ_DEPTH_SLOPE_DEG = 12.0
MIN_RADIUS_PX = 5.0  # >= 10 m diameter minimum (prevents accidental micro-clicks)


def compute_plane_detrended_metrics(dem_smooth: np.ndarray, slope_deg: np.ndarray,
                                    mask_bool: np.ndarray, dx: float, dy: float) -> dict:
    """Compute slope-invariant 3D concavity & rim-slope metrics for one crater polygon."""
    ys, xs = np.where(mask_bool)
    if len(ys) < 12:
        return {
            "area_m2": 0.0, "diam_m": 0.0, "bowl_depth_m": 0.0, "mean_drop_m": 0.0,
            "concave_frac": 0.0, "d_to_D": 0.0, "rim_slope_p95": 0.0, "hazardous": False,
        }

    area_m2 = float(len(ys) * dx * dy)
    eq_diam_m = float(2.0 * np.sqrt(area_m2 / np.pi))

    outer_m = min(15.0, max(5.0, 0.15 * eq_diam_m))
    pad_px = max(5, int(round(outer_m / dx)) + 2)

    h, w = dem_smooth.shape
    r0 = max(0, int(ys.min()) - pad_px)
    r1 = min(h, int(ys.max()) + pad_px + 1)
    c0 = max(0, int(xs.min()) - pad_px)
    c1 = min(w, int(xs.max()) + pad_px + 1)

    m_sub = mask_bool[r0:r1, c0:c1]
    dem_sub = dem_smooth[r0:r1, c0:c1]
    slp_sub = slope_deg[r0:r1, c0:c1]

    dist_out = distance_transform_edt(~m_sub, sampling=(dy, dx))
    dist_in = distance_transform_edt(m_sub, sampling=(dy, dx))

    outer_annulus = (dist_out >= 1.0) & (dist_out <= outer_m)
    rim_band = (dist_out <= 3.0) & (dist_in <= 3.0)

    ay, ax = np.where(outer_annulus)
    if len(ay) >= 12:
        A = np.column_stack([ax * dx, ay * dy, np.ones_like(ax, dtype=np.float64)])
        b = dem_sub[ay, ax].astype(np.float64)
        coeffs, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        iy, ix = np.where(m_sub)
        z_plane = coeffs[0] * (ix * dx) + coeffs[1] * (iy * dy) + coeffs[2]
        resid = dem_sub[iy, ix].astype(np.float64) - z_plane

        bowl_depth_m = max(0.0, float(-np.percentile(resid, 10)))
        mean_drop_m = float(-np.mean(resid))
        concave_frac = float(np.mean(resid < -0.25))
    else:
        bowl_depth_m, mean_drop_m, concave_frac = 0.0, 0.0, 0.0

    rim_slope_p95 = float(np.percentile(slp_sub[m_sub | rim_band], 95))
    d_to_D = bowl_depth_m / max(eq_diam_m, 1e-6)

    is_hazardous = (rim_slope_p95 >= HAZ_RIM_SLOPE_DEG) or (
        bowl_depth_m >= HAZ_DEPTH_M and rim_slope_p95 >= HAZ_DEPTH_SLOPE_DEG
    )

    return {
        "area_m2": round(area_m2, 1),
        "diam_m": round(eq_diam_m, 1),
        "bowl_depth_m": round(bowl_depth_m, 2),
        "mean_drop_m": round(mean_drop_m, 2),
        "concave_frac": round(concave_frac, 3),
        "d_to_D": round(d_to_D, 4),
        "rim_slope_p95": round(rim_slope_p95, 2),
        "hazardous": bool(is_hazardous),
    }


def poly_to_mask(poly: list, h: int, w: int) -> np.ndarray:
    pts = np.round(np.array(poly, dtype=np.float32)).astype(np.int32)
    pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
    m_u8 = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(m_u8, [pts], 1)
    return m_u8.astype(bool)


def circle_to_polygon(cx: float, cy: float, radius: float, n_pts: int = 40,
                      w: int = 1000, h: int = 1000) -> list:
    """Convert circle to polygon, smoothly clipping vertices along patch borders."""
    angles = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False)
    xs = np.clip(cx + radius * np.cos(angles), 0.0, w - 1.0)
    ys = np.clip(cy + radius * np.sin(angles), 0.0, h - 1.0)
    return [[round(float(x), 1), round(float(y), 1)] for x, y in zip(xs, ys)]


def save_patch_gt(patch_meta: dict, patch: dict, dem_smooth: np.ndarray,
                  slope_deg: np.ndarray, polygons: list) -> dict:
    """Save GT JSON, binary mask PNG, and Red/Green audit preview PNG."""
    pid = patch_meta["Patch_ID"]
    h, w = patch["dem"].shape
    dx, dy = patch["dx"], patch["dy"]

    all_mask = np.zeros((h, w), dtype=np.uint8)
    haz_mask = np.zeros((h, w), dtype=bool)
    shal_mask = np.zeros((h, w), dtype=bool)
    crater_records = []

    for poly in polygons:
        if len(poly) < 3:
            continue
        m = poly_to_mask(poly, h, w)
        if int(m.sum()) < 20:
            continue
        metrics = compute_plane_detrended_metrics(dem_smooth, slope_deg, m, dx, dy)
        all_mask[m] = 255
        if metrics["hazardous"]:
            haz_mask |= m
        else:
            shal_mask |= m
        crater_records.append({
            "id": len(crater_records) + 1,
            "polygon_xy": poly,
            **metrics,
        })

    payload = {
        "patch_id": pid,
        "region": patch_meta["Region"],
        "dem_col": int(patch_meta["DEM_Col"]),
        "dem_row": int(patch_meta["DEM_Row"]),
        "width_px": w,
        "height_px": h,
        "dx_m": round(dx, 5),
        "dy_m": round(dy, 5),
        "n_total": len(crater_records),
        "n_hazardous": sum(1 for c in crater_records if c["hazardous"]),
        "n_shallow": sum(1 for c in crater_records if not c["hazardous"]),
        "craters": crater_records,
    }

    json_path = GT_DIR / f"{pid}_gt.json"
    json_path.write_text(json.dumps(payload, indent=2))
    cv2.imwrite(str(GT_DIR / f"{pid}_gt_mask.png"), all_mask)

    vis = cv2.cvtColor(patch["opt_u8"], cv2.COLOR_GRAY2RGB).astype(np.float32)
    vis[shal_mask] = vis[shal_mask] * 0.60 + np.array([30, 220, 90], dtype=np.float32) * 0.40
    vis[haz_mask] = vis[haz_mask] * 0.50 + np.array([240, 45, 45], dtype=np.float32) * 0.50
    vis_u8 = np.clip(vis, 0, 255).astype(np.uint8)
    for rec in crater_records:
        pts = np.round(np.array(rec["polygon_xy"], dtype=np.float32)).astype(np.int32)
        col = (255, 60, 60) if rec["hazardous"] else (40, 240, 100)
        cv2.polylines(vis_u8, [pts], isClosed=True, color=col, thickness=2)
    cv2.imwrite(str(GT_DIR / f"{pid}_gt_preview.png"), cv2.cvtColor(vis_u8, cv2.COLOR_RGB2BGR))

    print(
        f"  [SAVED] {pid:14s} | Total={payload['n_total']:2d} "
        f"(Haz={payload['n_hazardous']:2d}, Shallow={payload['n_shallow']:2d}) -> {json_path.name}",
        flush=True,
    )
    return payload


class CraterAnnotator:
    def __init__(self, patch_rows: list, start_idx: int = 0):
        self.patch_rows = patch_rows
        self.idx = start_idx
        self.tool = "circle"         # "circle", "polygon", or "delete"
        self.show_overlay = False
        self.right_mode = "slope"    # "slope" or "relief"

        self.craters = []            # List of {"poly": [[x,y],...], "metrics": {...}}
        self.poly_in_progress = []
        self.drag_center = None
        self.drag_radius = 0.0
        self.dirty = False

        # Fixed layout axes (never shift or shrink on patch switch)
        self.fig = plt.figure(figsize=(15.2, 8.3))
        self.ax_opt = self.fig.add_axes([0.03, 0.13, 0.43, 0.75])
        self.ax_dem = self.fig.add_axes([0.485, 0.13, 0.43, 0.75], sharex=self.ax_opt, sharey=self.ax_opt)
        self.cax = self.fig.add_axes([0.925, 0.13, 0.016, 0.75])

        self.drawn_artists = []
        self.preview_artists = []

        self._build_buttons()

        self.fig.canvas.mpl_connect("button_press_event", self.on_press)
        self.fig.canvas.mpl_connect("motion_notify_event", self.on_move)
        self.fig.canvas.mpl_connect("button_release_event", self.on_release)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)

        self.load_current_patch()

    def _build_buttons(self):
        y, h = 0.025, 0.058
        specs = [
            ("prev",    [0.030, y, 0.085, h], "< Prev",       self.on_btn_prev),
            ("save",    [0.122, y, 0.072, h], "Save",         self.on_btn_save),
            ("next",    [0.201, y, 0.085, h], "Next >",       self.on_btn_next),
            ("circle",  [0.312, y, 0.082, h], "Circle",       lambda e: self.set_tool("circle")),
            ("polygon", [0.401, y, 0.088, h], "Polygon",      lambda e: self.set_tool("polygon")),
            ("delete",  [0.496, y, 0.082, h], "Delete",       lambda e: self.set_tool("delete")),
            ("undo",    [0.585, y, 0.072, h], "Undo",         self.on_btn_undo),
            ("demview", [0.683, y, 0.132, h], "DEM: Slope",   self.on_btn_demview),
            ("overlay", [0.822, y, 0.125, h], "Overlay: OFF", self.on_btn_overlay),
        ]
        self.buttons = {}
        for name, rect, label, cb in specs:
            bax = self.fig.add_axes(rect)
            btn = Button(bax, label, color="#E8ECEF", hovercolor="#D0D8DF")
            btn.label.set_fontsize(9.0)
            btn.label.set_fontweight("bold")
            btn.on_clicked(cb)
            self.buttons[name] = btn
        self._refresh_button_styles()

    def _refresh_button_styles(self):
        tool_colors = {
            "circle":  ("#2ECC71", "#27AE60"),
            "polygon": ("#F1C40F", "#D4AC0D"),
            "delete":  ("#E74C3C", "#C0392B"),
        }
        for tname in ("circle", "polygon", "delete"):
            btn = self.buttons[tname]
            if self.tool == tname:
                c, hc = tool_colors[tname]
                btn.color = c
                btn.hovercolor = hc
                btn.ax.set_facecolor(c)
            else:
                btn.color = "#E8ECEF"
                btn.hovercolor = "#D0D8DF"
                btn.ax.set_facecolor("#E8ECEF")

        self.buttons["demview"].label.set_text("DEM: Relief" if self.right_mode == "relief" else "DEM: Slope")
        self.buttons["overlay"].label.set_text("Overlay: ON" if self.show_overlay else "Overlay: OFF")

    def _done_count(self) -> int:
        return sum(1 for r in self.patch_rows if (GT_DIR / f"{r['Patch_ID']}_gt.json").exists())

    def _add_crater_record(self, poly: list) -> dict:
        h, w = self.patch["dem"].shape
        m = poly_to_mask(poly, h, w)
        metrics = compute_plane_detrended_metrics(
            self.dem_smooth, self.slope_deg, m, self.patch["dx"], self.patch["dy"]
        )
        return {"poly": poly, "metrics": metrics}

    def load_current_patch(self):
        self.meta = self.patch_rows[self.idx]
        pid = self.meta["Patch_ID"]
        print(f"\nLoading [{self.idx + 1}/{len(self.patch_rows)}] {pid} ({self.meta['Region']})...", flush=True)

        self.patch = load_hirise_patch(
            self.meta["Region"],
            int(self.meta["DEM_Col"]),
            int(self.meta["DEM_Row"]),
            int(self.meta["Width_px"]),
            int(self.meta["Height_px"]),
        )
        dx, dy = self.patch["dx"], self.patch["dy"]
        dem = self.patch["dem"]

        self.dem_smooth = gaussian_filter(dem, sigma=(1.5 / dy, 1.5 / dx))
        gy, gx = np.gradient(self.dem_smooth, dy, dx)
        self.slope_deg = np.degrees(np.arctan(np.hypot(gx, gy))).astype(np.float32)

        bg_trend = gaussian_filter(dem, sigma=(55.0 / dy, 55.0 / dx))
        self.local_relief = (self.dem_smooth - bg_trend).astype(np.float32)

        # Resume saved craters (and print their locations so nothing is mysterious)
        self.craters = []
        gt_json = GT_DIR / f"{pid}_gt.json"
        if gt_json.exists():
            data = json.loads(gt_json.read_text())
            for c in data.get("craters", []):
                poly = c.get("polygon_xy", [])
                if len(poly) >= 3:
                    self.craters.append(self._add_crater_record(poly))
            print(f"  Loaded {len(self.craters)} saved craters from {gt_json.name}", flush=True)
            for idx_c, rec in enumerate(self.craters, 1):
                arr = np.array(rec["poly"], dtype=np.float32)
                cx, cy = arr.mean(axis=0)
                m = rec["metrics"]
                tag = "HAZ" if m["hazardous"] else "SHAL"
                print(
                    f"    #{idx_c}: center=({cx:.0f},{cy:.0f}) | D={m['diam_m']:.1f}m | "
                    f"depth={m['bowl_depth_m']:.2f}m | rimSlope={m['rim_slope_p95']:.1f}° [{tag}]",
                    flush=True,
                )

        self.poly_in_progress = []
        self.drag_center = None
        self.dirty = False
        self.redraw_full(reset_view=True)

    def redraw_full(self, reset_view: bool = False):
        h, w = self.patch["dem"].shape
        if not reset_view:
            xlim = self.ax_opt.get_xlim()
            ylim = self.ax_opt.get_ylim()

        self.ax_opt.clear()
        self.ax_dem.clear()
        self.cax.clear()
        self.drawn_artists = []
        self.preview_artists = []

        self.ax_opt.imshow(self.patch["opt_u8"], cmap="gray", origin="upper", zorder=0)
        if self.show_overlay:
            self.ax_opt.imshow(self.slope_deg, cmap="inferno", vmin=0, vmax=30, alpha=0.35, origin="upper", zorder=1)
        self.ax_opt.set_title("HiRISE Optical (_RED_) — Red=Hazardous, Green=Shallow", fontsize=9.8, fontweight="bold")

        if self.right_mode == "slope":
            im = self.ax_dem.imshow(self.slope_deg, cmap="inferno", vmin=0, vmax=30, origin="upper", zorder=0)
            self.ax_dem.set_title("3D DEM Physical Slope (°)", fontsize=9.8, fontweight="bold")
            cbar_lbl = "Slope (°)"
        else:
            im = self.ax_dem.imshow(self.local_relief, cmap="RdBu", vmin=-12, vmax=12, origin="upper", zorder=0)
            self.ax_dem.set_title("Local Relief (m): BLUE = Concave Bowl | RED = Ridge", fontsize=9.8, fontweight="bold")
            cbar_lbl = "Local Relief (m)"

        self.fig.colorbar(im, cax=self.cax, label=cbar_lbl)

        if reset_view:
            self.ax_opt.set_xlim(-0.5, w - 0.5)
            self.ax_opt.set_ylim(h - 0.5, -0.5)
        else:
            self.ax_opt.set_xlim(xlim)
            self.ax_opt.set_ylim(ylim)

        self.redraw_polygons()

    def redraw_polygons(self):
        for art in self.drawn_artists:
            try:
                art.remove()
            except ValueError:
                pass
        self.drawn_artists = []

        for idx_c, rec in enumerate(self.craters, 1):
            arr = np.array(rec["poly"], dtype=np.float32)
            cx, cy = float(arr[:, 0].mean()), float(arr[:, 1].mean())
            is_haz = rec["metrics"]["hazardous"]
            ec = "#FF2E2E" if is_haz else "#00FF66"
            fc = (1.0, 0.18, 0.18, 0.24) if is_haz else (0.0, 1.0, 0.40, 0.20)

            for ax in (self.ax_opt, self.ax_dem):
                p = MplPolygon(arr, closed=True, facecolor=fc, edgecolor=ec, linewidth=2.2, zorder=10)
                ax.add_patch(p)
                self.drawn_artists.append(p)

                lbl = ax.text(
                    cx, cy, f"#{idx_c}",
                    color="white", fontsize=8.0, fontweight="bold",
                    ha="center", va="center", zorder=12,
                    bbox=dict(boxstyle="round,pad=0.14", facecolor=ec, edgecolor="black", lw=0.6, alpha=0.88),
                )
                self.drawn_artists.append(lbl)

        if len(self.poly_in_progress) >= 1:
            arr = np.array(self.poly_in_progress, dtype=np.float32)
            for ax in (self.ax_opt, self.ax_dem):
                line, = ax.plot(arr[:, 0], arr[:, 1], "-o", color="#FFE600", lw=2.0, ms=4.5, zorder=15)
                self.drawn_artists.append(line)

        self.update_banner()
        self.fig.canvas.draw()  # Synchronous draw fixes macOS repaint drops

    def clear_preview(self):
        for art in self.preview_artists:
            try:
                art.remove()
            except ValueError:
                pass
        self.preview_artists = []

    def update_banner(self):
        pid = self.meta["Patch_ID"]
        reg = self.meta["Region"]
        n_haz = sum(1 for c in self.craters if c["metrics"]["hazardous"])
        n_shal = len(self.craters) - n_haz
        save_txt = "UNSAVED*" if self.dirty else "SAVED"
        tool_help = {
            "circle":  "CIRCLE: Click crater center & drag to rim (auto-clips at image border)",
            "polygon": "POLYGON: Left-click rim vertices, Right-click or Enter to close",
            "delete":  "DELETE: Click directly on any numbered crater to remove it",
        }[self.tool]

        self.fig.suptitle(
            f"Patch [{self.idx + 1}/{len(self.patch_rows)}] {pid} ({reg})  |  "
            f"Craters: {len(self.craters)} ({n_haz} Red Haz, {n_shal} Green Shallow)  |  {save_txt}  |  Done: {self._done_count()}/{len(self.patch_rows)}\n"
            f"Active Tool -> {tool_help}   (Turn toolbar Zoom OFF before drawing)",
            fontsize=9.4, fontweight="bold", y=0.975,
        )

    def _toolbar_active(self) -> bool:
        tb = getattr(self.fig.canvas, "toolbar", None)
        return tb is not None and bool(getattr(tb, "mode", ""))

    def set_tool(self, tool_name: str):
        self.tool = tool_name
        self.poly_in_progress = []
        self.drag_center = None
        self.clear_preview()
        self._refresh_button_styles()
        self.redraw_polygons()

    def save_current(self):
        polys = [c["poly"] for c in self.craters]
        save_patch_gt(self.meta, self.patch, self.dem_smooth, self.slope_deg, polys)
        self.dirty = False
        self.update_banner()
        self.fig.canvas.draw()

    def _autosave_if_needed(self):
        pid = self.meta["Patch_ID"]
        gt_json = GT_DIR / f"{pid}_gt.json"
        if self.dirty or not gt_json.exists():
            self.save_current()

    # Button callbacks
    def on_btn_prev(self, event):
        self._autosave_if_needed()
        if self.idx > 0:
            self.idx -= 1
            self.load_current_patch()
        else:
            print("  Already at first patch (1/15).", flush=True)

    def on_btn_next(self, event):
        self._autosave_if_needed()
        if self.idx < len(self.patch_rows) - 1:
            self.idx += 1
            self.load_current_patch()
        else:
            print("  Reached last patch (15/15). Close window or press 'q' to view summary.", flush=True)

    def on_btn_save(self, event):
        self.save_current()

    def on_btn_undo(self, event):
        if self.poly_in_progress:
            self.poly_in_progress.pop()
            self.redraw_polygons()
        elif self.craters:
            self.craters.pop()
            self.dirty = True
            self.redraw_polygons()

    def on_btn_demview(self, event):
        self.right_mode = "relief" if self.right_mode == "slope" else "slope"
        self._refresh_button_styles()
        self.redraw_full(reset_view=False)

    def on_btn_overlay(self, event):
        self.show_overlay = not self.show_overlay
        self._refresh_button_styles()
        self.redraw_full(reset_view=False)

    # Mouse & keyboard handlers
    def on_press(self, event):
        if self._toolbar_active() or event.inaxes not in (self.ax_opt, self.ax_dem):
            return
        if event.xdata is None or event.ydata is None:
            return
        x, y = float(event.xdata), float(event.ydata)

        if self.tool == "circle":
            if event.button == 1:
                self.drag_center = (x, y)
                self.drag_radius = 0.0
        elif self.tool == "polygon":
            if event.button == 1:
                self.poly_in_progress.append([round(x, 1), round(y, 1)])
                self.redraw_polygons()
            elif event.button == 3:
                self.finish_polygon()
        elif self.tool == "delete":
            if event.button == 1:
                self.delete_at(x, y)

    def on_move(self, event):
        if self._toolbar_active() or self.tool != "circle" or self.drag_center is None:
            return
        if event.inaxes not in (self.ax_opt, self.ax_dem) or event.xdata is None or event.ydata is None:
            return

        cx, cy = self.drag_center
        self.drag_radius = float(np.hypot(event.xdata - cx, event.ydata - cy))
        self.clear_preview()
        if self.drag_radius >= MIN_RADIUS_PX:
            h, w = self.patch["dem"].shape
            pts = np.array(circle_to_polygon(cx, cy, self.drag_radius, n_pts=40, w=w, h=h), dtype=np.float32)
            for ax in (self.ax_opt, self.ax_dem):
                p = MplPolygon(pts, closed=True, facecolor=(1.0, 0.9, 0.0, 0.18),
                               edgecolor="#FFE600", linewidth=2.0, linestyle="--", zorder=14)
                ax.add_patch(p)
                self.preview_artists.append(p)
            self.fig.canvas.draw_idle()

    def on_release(self, event):
        if self._toolbar_active() or self.tool != "circle" or self.drag_center is None:
            return
        cx, cy = self.drag_center
        r = self.drag_radius
        self.drag_center = None
        self.drag_radius = 0.0
        self.clear_preview()

        if r >= MIN_RADIUS_PX:
            h, w = self.patch["dem"].shape
            poly = circle_to_polygon(cx, cy, r, n_pts=40, w=w, h=h)
            rec = self._add_crater_record(poly)
            self.craters.append(rec)
            self.dirty = True
            m = rec["metrics"]
            tag = "HAZ" if m["hazardous"] else "SHAL"
            print(
                f"  + Added #{len(self.craters)} | D={m['diam_m']:.1f}m | depth={m['bowl_depth_m']:.2f}m | "
                f"rimSlope={m['rim_slope_p95']:.1f}° [{tag}]",
                flush=True,
            )
            self.redraw_polygons()
        else:
            self.fig.canvas.draw()

    def finish_polygon(self):
        if len(self.poly_in_progress) >= 3:
            rec = self._add_crater_record(self.poly_in_progress)
            self.craters.append(rec)
            self.dirty = True
            m = rec["metrics"]
            tag = "HAZ" if m["hazardous"] else "SHAL"
            print(
                f"  + Added #{len(self.craters)} (poly) | D={m['diam_m']:.1f}m | "
                f"depth={m['bowl_depth_m']:.2f}m | rimSlope={m['rim_slope_p95']:.1f}° [{tag}]",
                flush=True,
            )
        self.poly_in_progress = []
        self.redraw_polygons()

    def delete_at(self, x: float, y: float):
        if not self.craters:
            return
        h, w = self.patch["dem"].shape
        xi, yi = int(np.clip(round(x), 0, w - 1)), int(np.clip(round(y), 0, h - 1))

        # First check if click landed directly inside a crater polygon
        hit_idx = -1
        for i in range(len(self.craters) - 1, -1, -1):
            m = poly_to_mask(self.craters[i]["poly"], h, w)
            if m[yi, xi]:
                hit_idx = i
                break

        # Fallback: nearest crater center within 45 px
        if hit_idx < 0:
            best_d = 45.0
            for i, rec in enumerate(self.craters):
                arr = np.array(rec["poly"], dtype=np.float32)
                d = float(np.hypot(arr[:, 0].mean() - x, arr[:, 1].mean() - y))
                if d < best_d:
                    best_d = d
                    hit_idx = i

        if hit_idx >= 0:
            self.craters.pop(hit_idx)
            self.dirty = True
            print(f"  - Deleted crater #{hit_idx + 1} (remaining: {len(self.craters)})", flush=True)
            self.redraw_polygons()

    def on_key(self, event):
        k = (event.key or "").lower()
        if k == "enter" and self.tool == "polygon":
            self.finish_polygon()
        elif k == "escape":
            self.poly_in_progress = []
            self.drag_center = None
            self.clear_preview()
            self.redraw_polygons()
        elif k == "right":
            self.on_btn_next(None)
        elif k == "left":
            self.on_btn_prev(None)
        elif k == "q":
            self._autosave_if_needed()
            plt.close(self.fig)


def export_summary(patch_rows: list):
    """Compile hirise_gt_annotations/gt_summary.csv and print audit table."""
    print("\n" + "=" * 98)
    print("INDEPENDENT HiRISE GROUND-TRUTH CRATER SUMMARY (hirise_gt_annotations/)")
    print("=" * 98)
    rows = []
    tot_all = tot_haz = tot_shal = 0
    done_cnt = 0

    for r in patch_rows:
        pid = r["Patch_ID"]
        jf = GT_DIR / f"{pid}_gt.json"
        if not jf.exists():
            print(f"  {pid:14s} | [NOT ANNOTATED YET]")
            continue
        done_cnt += 1
        d = json.loads(jf.read_text())
        craters = d["craters"]
        diams = [c["diam_m"] for c in craters]
        depths = [c["bowl_depth_m"] for c in craters]
        tot_all += d["n_total"]
        tot_haz += d["n_hazardous"]
        tot_shal += d["n_shallow"]

        row = {
            "Patch_ID": pid,
            "Region": d["region"],
            "GT_Total": d["n_total"],
            "GT_Hazardous": d["n_hazardous"],
            "GT_Shallow": d["n_shallow"],
            "Min_Diam_m": round(min(diams), 1) if diams else 0.0,
            "Max_Diam_m": round(max(diams), 1) if diams else 0.0,
            "Max_BowlDepth_m": round(max(depths), 2) if depths else 0.0,
        }
        rows.append(row)
        print(
            f"  {pid:14s} | {d['region']:16s} | Total={d['n_total']:2d} "
            f"(Haz={d['n_hazardous']:2d}, Shal={d['n_shallow']:2d}) | "
            f"Diam={row['Min_Diam_m']:4.1f}-{row['Max_Diam_m']:5.1f}m | MaxDepth={row['Max_BowlDepth_m']:5.2f}m"
        )

    if rows:
        csv_out = GT_DIR / "gt_summary.csv"
        with open(csv_out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        print("-" * 98)
        print(f"  ANNOTATED: {done_cnt}/{len(patch_rows)} patches | TOTAL GT CRATERS: {tot_all} (Haz={tot_haz}, Shallow={tot_shal})")
        print(f"  Summary CSV saved to: {csv_out.resolve()}")
    print("=" * 98)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--patch", type=str, default=None, help="Jump directly to a specific Patch_ID (e.g., Arcadia_P1)")
    parser.add_argument("--summary", action="store_true", help="Print summary table without launching GUI")
    args = parser.parse_args()

    with open(PATCHES_CSV, newline="") as f:
        patch_rows = list(csv.DictReader(f))

    if args.summary:
        export_summary(patch_rows)
        return

    start_idx = 0
    if args.patch:
        matches = [i for i, r in enumerate(patch_rows) if r["Patch_ID"].lower() == args.patch.lower()]
        if not matches:
            raise ValueError(f"Patch '{args.patch}' not found in {PATCHES_CSV}")
        start_idx = matches[0]
    else:
        for i, r in enumerate(patch_rows):
            if not (GT_DIR / f"{r['Patch_ID']}_gt.json").exists():
                start_idx = i
                break

    annotator = CraterAnnotator(patch_rows, start_idx=start_idx)
    plt.show()
    export_summary(patch_rows)


if __name__ == "__main__":
    main()
