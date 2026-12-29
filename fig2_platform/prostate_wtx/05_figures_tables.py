#!/usr/bin/env python
"""Figures (PNG+PDF) and the Fig 1 summary table, from the small CSV/JSON outputs that were
copied back from cayuga into ../results/. Runs locally."""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import json
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

E = Path(SAHA_DATA_DIR, "analysis/E_pros_depth")
R = E / "results"; F = E / "figures"; F.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})
C19, C1K, CRND, CX = "#1f4e79", "#b22234", "#9e9e9e", "#e08214"


def save(fig, name):
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(F / f"{name}.{ext}", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------- analysis 1
osum = pd.read_csv(R / "a1/oracle_type_state_recovery_summary.csv")
otype = pd.read_csv(R / "a1/oracle_per_type.csv"); ostate = pd.read_csv(R / "a1/oracle_per_state.csv")
tpc = pd.read_parquet(R / "a1/transcripts_per_cell.parquet")
LBL = {"19K_seed1": ("19K (re-seeded)", C19), "UCC1K": ("UCC 1K subset", C1K), "rand1k_s0": ("random 1K", CRND)}
fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.1))
for p, (lab, col) in LBL.items():
    for q in ([p] if p != "rand1k_s0" else ["rand1k_s0", "rand1k_s1", "rand1k_s2"]):
        d = osum[osum.panel == q]
        ax[0].plot(d.resolution, d.ARI_type, "o-", c=col, ms=3, lw=1, label=lab if q == p else None)
        ax[0].plot(d.resolution, d.ARI_state, "s--", c=col, ms=2, lw=.7)
ax[0].set(xlabel="Leiden resolution", ylabel="ARI vs 19K reference", ylim=(0, .6),
          title="solid: types, dashed: states"); ax[0].legend(frameon=False, fontsize=5)
st = ostate[ostate.resolution == 2.0].pivot_table(index="label", columns="panel", values="f1")
rnd = st[[c for c in st if c.startswith("rand")]].mean(1)
ax[1].scatter(st["19K_seed1"], st["UCC1K"], s=7, c=C1K, label="UCC 1K")
ax[1].scatter(st["19K_seed1"], rnd, s=7, c=CRND, label="random 1K (mean)")
ax[1].plot([0, 1], [0, 1], "k:", lw=.6)
ax[1].set(xlabel="state F1, 19K re-seed", ylabel="state F1, 1K", title="23 states, res 2.0",
          xlim=(-.02, 1), ylim=(-.02, 1)); ax[1].legend(frameon=False, fontsize=5)
ty = otype[otype.resolution == 1.0].pivot_table(index="label", columns="panel", values="f1")
ty["rand"] = ty[[c for c in ty if c.startswith("rand")]].mean(1)
ty = ty.sort_values("19K_seed1")
y = np.arange(len(ty))
for k, (c, col) in enumerate([("19K_seed1", C19), ("UCC1K", C1K), ("rand", CRND)]):
    ax[2].barh(y + (k - 1) * .27, ty[c], height=.27, color=col)
ax[2].set_yticks(y, ty.index, fontsize=5); ax[2].set(xlabel="type F1 (oracle), res 1.0", xlim=(0, 1))
ax[3].hist(np.log10(tpc.tx_19k), bins=80, color=C19, alpha=.7, label="19K total")
ax[3].hist(np.log10(tpc.tx_1k.clip(lower=1)), bins=80, color=C1K, alpha=.7, label="UCC 1K subset")
ax[3].set(xlabel="log10 tx / cell", ylabel="cells"); ax[3].legend(frameon=False, fontsize=6)
save(fig, "A1_insilico_1k")

# ---------------------------------------------------------------- analysis 2
pc = pd.read_csv(R / "a2/per_core_cosmx_vs_xenium.csv")
cm = pd.read_csv(R / "a2/core_by_core_rho_matrix.csv")
fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.0))
for i, (s, d) in enumerate(pc.groupby("slide")):
    ax[0].scatter(np.full(len(d), i) + np.random.default_rng(0).uniform(-.15, .15, len(d)),
                  d.pseudobulk_spearman, s=6, c=C19)
    mm = cm[(cm.slide == s) & ~cm.matched].rho
    ax[0].scatter([i + .4], [mm.median()], marker="_", s=80, c=CRND)
ax[0].set_xticks([0, 1], sorted(pc.slide.unique())); ax[0].set(ylabel="pseudobulk Spearman ρ",
                                                                title="per core (grey: mismatched)")
cc = pd.read_csv(R / "a2/core_by_core_contrast_rho_matrix.csv")
for i, (s, d) in enumerate(cc.groupby("slide")):
    ax[1].violinplot([d[~d.matched].rho, d[d.matched].rho], positions=[2 * i, 2 * i + .8], widths=.7,
                     showmedians=True)
ax[1].set_xticks([0, .8, 2, 2.8], ["A2\nother", "A2\nsame", "A3\nother", "A3\nsame"], fontsize=6)
ax[1].axhline(0, c="k", lw=.4)
ax[1].set(ylabel="core-contrast ρ", title="core vs slide mean")
ax[2].scatter(pc.cosmx_shared_tx_per_um2_cell, pc.xenium_shared_tx_per_um2_cell, s=6, c=C19)
lim = max(pc.cosmx_shared_tx_per_um2_cell.max(), pc.xenium_shared_tx_per_um2_cell.max()) * 1.05
ax[2].plot([0, lim], [0, lim], "k:", lw=.6)
ax[2].set(xlabel="CosMx tx/µm² cell", ylabel="Xenium tx/µm² cell")
cats = [c.removeprefix("cosmx_frac_") for c in pc if c.startswith("cosmx_frac_")]
for t in cats:
    ax[3].scatter(pc[f"cosmx_frac_{t}"], pc[f"xenium_frac_{t}"], s=4, label=t)
ax[3].plot([0, 1], [0, 1], "k:", lw=.6)
ax[3].set(xlabel="CosMx fraction", ylabel="Xenium fraction", title="composition per core")
ax[3].legend(frameon=False, fontsize=4, ncol=2)
save(fig, "A2_cosmx_vs_xenium")

# ---------------------------------------------------------------- analysis 3
mr = pd.read_csv(R / "a3/match_rate_vs_tolerance.csv")
pm = pd.read_csv(R / "a3/per_marker_rho.csv")
ct = pd.read_csv(R / "a3/per_marker_celltype_rho.csv")
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.2))
for s, d in mr[mr.offset_corrected].groupby("slide"):
    ax[0].plot(d.tol_um, d.frac_rna_matched, "o-", ms=3, lw=1, label=f"{s}")
    ax[0].plot(d.tol_um, d.chance_frac_rna, ":", lw=1, c="k" if s == "A2" else CRND)
ax[0].axvline(3, c="k", lw=.5, ls="--")
ax[0].set(xlabel="tolerance (µm)", ylabel="fraction RNA cells matched (MNN)",
          title="dotted: chance (25 µm shift)"); ax[0].legend(frameon=False, fontsize=6)
p2 = pm.pivot_table(index="protein", columns="slide", values="rho_matched_cell").mean(1).sort_values().iloc[-25:]
nb = pm.pivot_table(index="protein", columns="slide", values="rho_neighbour_8_20um").mean(1)[p2.index]
ax[1].barh(range(len(p2)), p2, color=C19, label="matched cell (≤3 µm)")
ax[1].scatter(nb, range(len(p2)), s=4, c=CX, zorder=3, label="neighbour 8–20 µm")
ax[1].set_yticks(range(len(p2)), p2.index, fontsize=5); ax[1].set(xlabel="per-cell Spearman ρ", title="top 25 of 62 markers")
ax[1].legend(frameon=False, fontsize=5)
c2 = ct.groupby("protein")[["rho_celltype_matched", "rho_celltype_unmatched_celesta"]].mean()
ax[2].boxplot([c2.rho_celltype_matched.dropna(), c2.rho_celltype_unmatched_celesta.dropna()],
              labels=["matched,\nRNA types", "unmatched,\nCELESTA types"], widths=.5)
ax[2].axhline(0.32, c=C1K, ls="--", lw=.8); ax[2].text(1.5, 0.34, "breadth tier ρ=0.32", fontsize=6, c=C1K)
ax[2].set(ylabel="cell-type-level ρ per marker")
save(fig, "A3_rna_protein")

# ---------------------------------------------------------------- Fig 1 table
s1 = json.load(open(R / "a1/summary.json")); s2 = json.load(open(R / "a2/summary.json"))
s3 = json.load(open(R / "a3/summary.json")); reg = json.load(open(R / "he_registration.json"))
rows = []
for s in ["A2", "A3"]:
    rows.append({
        "Slide": f"PROS_{s}", "Cases": {"A2": 3, "A3": 4}[s],  # patients, from the lead's TMA case list (2026-11-18)
        "Cores (CosMx)": 31 if s == "A2" else f"{s2[s]['n_cores_cosmx']} geometric ({s2[s]['n_cores_compared']} compared); donor map pending",
        "CosMx 19K RNA cells": s3[s]["n_rna"], "CosMx 64-plex protein cells": s3[s]["n_protein"],
        "Xenium 5K cells (QC, total_counts>=20)": s2[s]["xenium_cells_qc"],
        "Panels": "CosMx 19K RNA (18,934 targets) + CosMx 64-plex protein (same section); Xenium Prime 5K (5,001; serial section)",
        "CosMx FOVs": reg[s]["n_fov"],
        "H&E->CosMx RNA median error (um, held-out)": round(reg[s]["rna_um"], 2),
        "H&E->CosMx protein median error (um, held-out)": round(reg[s]["prt_um"], 2),
        "Protein->RNA tissue displacement (um)": reg[s]["displacement_um"],
        "Xenium->CosMx": "core-level (serial section); cell-density registration",
    })
pd.DataFrame(rows).to_csv(E / "Fig1_depth_tier_summary_table.csv", index=False)
print(pd.DataFrame(rows).T.to_string())
