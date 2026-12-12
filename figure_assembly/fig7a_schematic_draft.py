"""Fig 6A design schematic (was Fig 7A). Layout draft for the lead to redraw at high resolution.
draw(path, w_mm, h_mm) is used by fig7_v3.py (Figure 6) at slot size; running this file writes
fig7a_schematic_draft.{png,pdf}. Counts: cohort 2 from D_platform/source_data/dulai/1_measurements.csv
(15 patients, 20 blocks: 6 ileum + 14 rectum); cohort 1 / healthy reference from the B_ibd cache."""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Polygon, Ellipse
import style as S

OUT = Path(SAHA_DATA_DIR, "manuscript/figures")
GREY = "#666666"
MUC, MUC_E, MUS = "#f2b8cf", "#b0306b", "#e9cfd9"  # H&E-like mucosa / edge / muscle
COHORTS = [  # (key, tissues, n label, platform chips)
    ("cohort 1", ["ileum"], "6 patients · 8 samples", ["CosMx 6K"]),
    ("cohort 2", ["ileum", "rectum"], "15 patients · 20 blocks", ["CosMx 6K", "CosMx 1K", "Xenium 5K", "Xenium 377"]),
    ("healthy reference", ["ileum"], "4 donors · 12 sections", ["CosMx 1K"]),
]
STEPS = [("integrate", "lineages"), ("compare", "composition"), ("compare", "epithelial\ngene score")]  # r13: IFN-γ steps withdrawn


def tissue(ax, x, y, w, h, kind):
    """Small tissue-section icon, lower-left at (x, y): muscle band + mucosa with villi (ileum) or crypts (rectum)."""
    mb = h * .3
    ax.add_patch(Rectangle((x, y), w, mb, fc=MUS, ec=MUC_E, lw=.4))
    if kind == "ileum":
        n, top = 4, y + h
        ax.add_patch(Rectangle((x, y + mb), w, h * .22, fc=MUC, ec="none"))
        for i in range(n):  # villi = rounded fingers
            cx, vw = x + (i + .5) * w / n, w / n * .62
            ax.add_patch(FancyBboxPatch((cx - vw / 2, y + mb), vw, top - y - mb, boxstyle=f"round,pad=0,rounding_size={vw / 2}",
                                        fc=MUC, ec=MUC_E, lw=.4))
    else:  # rectum: flat mucosa with crypt slits
        ax.add_patch(Rectangle((x, y + mb), w, h * .62, fc=MUC, ec=MUC_E, lw=.4))
        for i in range(5):
            cx = x + (i + .5) * w / 5
            ax.add_patch(Ellipse((cx, y + mb + h * .38), w / 5 * .32, h * .42, fc="white", ec=MUC_E, lw=.3))


def chip(ax, x, y, name, fs=6.5):
    """Platform chip, left-centre at (x, y); width from the rendered text. Returns its width (mm)."""
    light = name in ("CosMx 1K", "Xenium 377")
    t = ax.text(x + .8, y - .05, name, ha="left", va="center", fontsize=fs, color="k" if light else "white", zorder=3)
    fig = ax.figure
    bb = t.get_window_extent(fig.canvas.get_renderer())
    cw = bb.width / fig.dpi / S.MM + 1.6
    ax.add_patch(FancyBboxPatch((x, y - 1.3), cw, 2.6, boxstyle="round,pad=0,rounding_size=.9",
                                fc=S.PLATFORM_COL[name], ec="none", zorder=2))
    return cw


def draw(path, w_mm=46, h_mm=52, dpi=450, title=None):
    fig = plt.figure(figsize=(w_mm * S.MM, h_mm * S.MM))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, w_mm); ax.set_ylim(0, h_mm); ax.axis("off")
    ix, tx, xr = .4, 10.2, w_mm - 1.2   # icon x, text x, right rail x
    RH = [10.6, 13.6, 10.6]  # row heights (cohort 2 has two chip rows)
    ys, top = [], h_mm - .5
    if title:  # finding-style panel title
        ax.text(0, top, title, fontsize=7, weight="bold", va="top")
        top -= 4.2
    for i, ((key, tis, nlab, chips), rh) in enumerate(zip(COHORTS, RH)):
        col = S.COHORT_COL[key]
        if len(tis) == 1:
            tissue(ax, ix, top - 8.2, 8.4, 6.2, tis[0])
        else:  # ileum + rectum, stacked
            tissue(ax, ix, top - 5.6, 8.4, 4.6, "ileum"); tissue(ax, ix, top - 10.6, 8.4, 3.8, "rectum")
        ax.text(tx, top - .4, {"cohort 1": "Crohn's disease cohort", "cohort 2": "independent IBD cohort"}.get(key, key), color=col, fontsize=7, weight="bold", va="top")
        ax.text(tx, top - 3.6, nlab, fontsize=6.5, va="top", color=S.NEUTRAL)
        cx, cy = tx, top - 7.9
        for k, c in enumerate(chips):
            if k == 2:
                cx, cy = tx, cy - 3.1
            cx += chip(ax, cx, cy, c) + .8
        ys.append(top - 4.5)
        ax.plot([xr - .9, xr], [ys[-1]] * 2, color=GREY, lw=.7)  # spur into the right rail
        top -= rh
    yb = top - .4  # rail joins the cohorts, then turns down to the shared steps
    ax.plot([xr, xr], [ys[0], yb], color=GREY, lw=.7)
    sw, ga = (w_mm - 1 - 2 * 3.2) / 3, 3.2
    y1 = yb - 2.6
    xa = .5 + sw / 2  # rail runs left along the bottom, then into the first step
    ax.plot([xr, xa], [yb, yb], color=GREY, lw=.7)
    ax.annotate("", (xa, y1), (xa, yb), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=.7, shrinkA=0, shrinkB=0))
    bh = 6.4
    for k, (s, sub) in enumerate(STEPS):
        x0 = .5 + k * (sw + ga)
        ax.add_patch(FancyBboxPatch((x0, y1 - bh), sw, bh, boxstyle="round,pad=0,rounding_size=1",
                                    fc="#f2f2f2", ec=GREY, lw=.6))
        ax.text(x0 + sw / 2, y1 - bh / 2, s, ha="center", va="center", fontsize=6.5, weight="bold", linespacing=1.0)
        if sub:
            ax.text(x0 + sw / 2, y1 - bh - .6, sub, ha="center", va="top", fontsize=6.5, color=S.NEUTRAL, linespacing=1.0)
        if k:
            ax.annotate("", (x0, y1 - bh / 2), (x0 - ga, y1 - bh / 2),
                        arrowprops=dict(arrowstyle="-|>", color=GREY, lw=.7, shrinkA=.3, shrinkB=.3))
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


if __name__ == "__main__":
    draw(OUT / "fig7a_schematic_draft.png", dpi=600)
    draw(OUT / "fig7a_schematic_draft.pdf")
