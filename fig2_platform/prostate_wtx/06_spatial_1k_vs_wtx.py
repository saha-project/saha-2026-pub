#!/usr/bin/env python
"""Spatial maps: WTx vs in-silico CosMx 1K labels on the same cells (PROS A2+A3).

Types = Leiden r1.0, states = Leiden r2.0 (as Fig 2F). Each 1K cluster takes the WTx
label it mostly contains (oracle mapping, same as 01c_reference_types.py), so the 1K map
is the most generous annotation that panel allows. Unresolved WTx cells are grey in all
panels. Inputs: out/a1/cell_labels.parquet, out/a1/ref_types.parquet, export zarrs.
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md

from pathlib import Path
import colorsys
import numpy as np, pandas as pd, zarr
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from anndata.experimental import read_elem

E = Path(SAHA_DATA_DIR, "analysis/E_pros_depth")
A1 = E / "out/a1"; OUT = A1 / "spatial"
EX = f"{SAHA_DATA_DIR}/release_v2/export"
TYPE_COL = {
    "Luminal epithelial": "#1f77b4", "Basal epithelial": "#9467bd",
    "Club/hillock epithelial": "#17becf", "Seminal vesicle/ED epithelium": "#bcbd22",
    "Smooth muscle": "#d62728", "Fibroblast": "#ff7f0e", "Endothelial": "#e377c2",
    "Plasma cell": "#2ca02c", "Mast cell": "#8c564b", "Myeloid": "#7f7f7f",
}
GREY = "#e6e6e6"


def oracle(ref, test, ok):
    """Map each test cluster to its majority ref label (computed on resolved cells)."""
    m = pd.crosstab(test[ok], ref[ok]).idxmax(axis=1)
    return pd.Series(test).map(m).fillna("Unresolved").values


def state_colors(states_by_type):
    """Shades of each type's hue, so merged states read as one flat colour."""
    out = {}
    for t, sts in states_by_type.items():
        h, l, s = colorsys.rgb_to_hls(*to_rgb(TYPE_COL[t]))
        for i, st in enumerate(sorted(sts)):
            li = 0.5 if len(sts) == 1 else 0.28 + 0.44 * i / (len(sts) - 1)
            out[st] = colorsys.hls_to_rgb(h, li, s)
    return out


def coords():
    parts = []
    for s in ["A2", "A3"]:
        g = zarr.open(f"{EX}/SAHA_CosMx_PROS_{s}.zarr/tables/rna", mode="r")
        cell = read_elem(g["obs"])["cell"].astype(str).values
        xy = read_elem(g["obsm"]["global"]) * 0.12031          # px -> um, as 01_insilico_1k.py
        parts.append(pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1]}, index=[f"{s}_{c}" for c in cell]))
    return pd.concat(parts)


def panel(ax, d, col, cmap, title):
    c = [cmap.get(v, GREY) for v in d[col]]
    ax.scatter(d.x, d.y, c=c, s=1.2, linewidths=0, rasterized=True)
    ax.set_title(title, fontsize=9); ax.set_aspect("equal"); ax.invert_yaxis(); ax.axis("off")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cl = pd.read_parquet(A1 / "cell_labels.parquet").join(pd.read_parquet(A1 / "ref_types.parquet"))
    cl = cl.join(coords(), how="left")
    assert cl.x.notna().all(), "coordinate join failed"
    ok = (cl.ref_type != "Unresolved").values
    cl["type_1k"] = oracle(cl.ref_type.values, cl["leiden_UCC1K_r1.0"].astype(str).values, ok)
    cl["state_1k"] = oracle(cl.ref_state.values, cl["leiden_UCC1K_r2.0"].astype(str).values, ok)
    for c in ["type_1k", "state_1k"]:                     # same cells in every panel
        cl.loc[~ok, c] = "Unresolved"
    cl["type_ok"] = cl.ref_type == cl.type_1k
    cl["state_ok"] = cl.ref_state == cl.state_1k

    sbt = cl[ok].groupby("ref_type").ref_state.unique().to_dict()
    SCOL = state_colors(sbt)
    MCOL = {True: "#bdbdbd", False: "#b22234"}

    # pick cores: enough resolved cells, high type accuracy, low state accuracy, many states
    g = cl[ok].groupby(["slide", "Core_ID"])
    cs = pd.DataFrame({"n": g.size(), "type_acc": g.type_ok.mean(), "state_acc": g.state_ok.mean(),
                       "n_states": g.ref_state.nunique()}).query("n >= 1500")
    cs["score"] = cs.type_acc - cs.state_acc + 0.01 * cs.n_states
    cs.sort_values("score", ascending=False).to_csv(OUT / "core_ranking.csv")
    print(cs.sort_values("score", ascending=False).head(8).to_string(), flush=True)
    print("pooled acc type %.3f state %.3f" % (cl[ok].type_ok.mean(), cl[ok].state_ok.mean()))

    for (s, core), r in cs.sort_values("score", ascending=False).head(4).iterrows():
        d = cl[(cl.slide == s) & (cl.Core_ID == core)]
        dk = d[d.ref_type != "Unresolved"]
        fig, ax = plt.subplots(2, 3, figsize=(11, 7.4))
        panel(ax[0, 0], d, "ref_type", TYPE_COL, "WTx (18,935 genes): cell type")
        panel(ax[0, 1], d, "type_1k", TYPE_COL, "1K panel subset: cell type")
        d2 = d.assign(m=np.where(d.ref_type == "Unresolved", "u", d.type_ok))
        panel(ax[0, 2], d2.assign(m=d2.m.map({"True": True, "False": False}).astype(object)), "m", MCOL,
              f"disagree (red): {1 - dk.type_ok.mean():.0%} of cells")
        panel(ax[1, 0], d, "ref_state", SCOL, "WTx: cell state")
        panel(ax[1, 1], d, "state_1k", SCOL, "1K panel subset: cell state")
        d3 = d.assign(m=np.where(d.ref_type == "Unresolved", "u", d.state_ok))
        panel(ax[1, 2], d3.assign(m=d3.m.map({"True": True, "False": False}).astype(object)), "m", MCOL,
              f"disagree (red): {1 - dk.state_ok.mean():.0%} of cells")
        # legends: types; states present in this core
        th = [plt.Line2D([], [], marker="o", ls="", color=TYPE_COL[t], label=t) for t in TYPE_COL
              if t in set(d.ref_type)] + [plt.Line2D([], [], marker="o", ls="", color=GREY, label="Unresolved")]
        fig.legend(handles=th, loc="upper left", bbox_to_anchor=(0.0, 0.0), ncol=4, fontsize=7, frameon=False,
                   title="Cell type (row 1); states are shades of their type's colour (row 2)", title_fontsize=7)
        sh = [plt.Line2D([], [], marker="o", ls="", color=SCOL[st], label=st)
              for st in sorted(set(dk.ref_state), key=lambda x: (cl.ref_type[cl.ref_state == x].iat[0], x))]
        fig.legend(handles=sh, loc="upper left", bbox_to_anchor=(0.0, -0.09), ncol=3, fontsize=6, frameon=False)
        fig.suptitle(f"PROS {s} core {int(core)}: same cells, WTx vs 1K-gene subset "
                     f"(n = {len(dk):,} resolved cells)", fontsize=10)
        fig.tight_layout()
        stem = OUT / f"spatial_1k_vs_wtx_{s}_core{int(core)}"
        fig.savefig(f"{stem}.png", dpi=250, bbox_inches="tight"); fig.savefig(f"{stem}.pdf", bbox_inches="tight")
        plt.close(fig)
        print("wrote", stem, flush=True)
    cl[["slide", "Core_ID", "x", "y", "ref_type", "type_1k", "ref_state", "state_1k"]].to_parquet(
        OUT / "spatial_labels_wtx_vs_1k.parquet")


if __name__ == "__main__":
    main()
