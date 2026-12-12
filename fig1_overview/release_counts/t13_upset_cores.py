"""Task 13: donor-core overlap of CosMx RNA / CosMx protein / Xenium RNA / H&E (v1 release).
Sources: zenodo/measurements.csv (core x acquisition) + zenodo/he_status.csv (per acquisition).
H&E is per acquisition, so a core counts as H&E+ if any acquisition covering it has H&E of that status.
ponytail: hand-rolled UpSet in matplotlib (upsetplot not installed)."""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import pandas as pd, matplotlib.pyplot as plt, os
R = f"{SAHA_DATA_DIR}/saha-data-access/zenodo/"
OUT = os.path.dirname(os.path.abspath(__file__))
m = pd.read_csv(R + "measurements.csv"); he = pd.read_csv(R + "he_status.csv")
m["mod"] = m.platform.str.cat(m.assay_type, sep=" ").map({"cosmx rna": "CosMx RNA", "cosmx protein": "CosMx protein", "xenium rna": "Xenium RNA"})
assert m["mod"].notna().all()
m = m.merge(he[["sample_id", "status"]], on="sample_id", how="left")
assert m.status.notna().all()
cores = sorted(m.donor_core.unique())
S = {k: set(m.loc[m["mod"] == k, "donor_core"]) for k in ["CosMx RNA", "CosMx protein", "Xenium RNA"]}
S_any = set(m.loc[m.status != "no H&E", "donor_core"]); S_al = set(m.loc[m.status == "aligned (cell-level)", "donor_core"])
r, p, x = S["CosMx RNA"], S["CosMx protein"], S["Xenium RNA"]
checks = {"cores": len(cores), "CosMx RNA": len(r), "CosMx protein": len(p), "Xenium RNA": len(x),
          "RNA+protein": len(r & p), "CosMx RNA+Xenium": len(r & x), "CosMx (any)+Xenium": len((r | p) & x), "all three": len(r & p & x),
          "H&E any": len(S_any), "H&E aligned": len(S_al), "all three + H&E any": len(r & p & x & S_any), "all three + H&E aligned": len(r & p & x & S_al)}
for k, v in checks.items(): print(f"{k:28s} {v}")
assert (checks["RNA+protein"], checks["CosMx RNA+Xenium"], checks["all three"]) == (82, 41, 21), "expected 82/41/21"
pd.Series(checks).to_csv(f"{OUT}/t13_core_overlaps.csv", header=["n_cores"])

def upset(sets, fname, title):
    names = list(sets)
    memb = pd.DataFrame({n: [c in sets[n] for c in cores] for n in names}, index=cores)
    combos = memb.value_counts().sort_values(ascending=False)
    combos = combos[[any(k) for k in combos.index]]
    fig = plt.figure(figsize=(2.4 + 0.42 * len(combos), 4.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[2.2, 1], width_ratios=[1, 3.2], hspace=0.05, wspace=1.1)
    ax_bar, ax_dot, ax_set = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[1, 0])
    xs = range(len(combos))
    ax_bar.bar(xs, combos.values, color="#333")
    for i, v in zip(xs, combos.values): ax_bar.text(i, v, str(v), ha="center", va="bottom", fontsize=7)
    ax_bar.set_xticks([]); ax_bar.set_ylabel("donor cores"); ax_bar.spines[["top", "right"]].set_visible(False); ax_bar.set_title(title, fontsize=9)
    for i, k in enumerate(combos.index):
        on = [j for j, b in enumerate(k) if b]
        ax_dot.scatter([i] * len(names), range(len(names)), color="#ddd", s=30, zorder=1)
        ax_dot.scatter([i] * len(on), on, color="#333", s=30, zorder=2)
        if len(on) > 1: ax_dot.plot([i, i], [min(on), max(on)], color="#333", lw=1.5, zorder=2)
    ax_dot.set_yticks(range(len(names))); ax_dot.set_yticklabels([f"{n} ({len(sets[n])})" for n in names], fontsize=7); ax_dot.tick_params(axis="y", length=0); ax_dot.set_xticks([]); ax_dot.set_xlim(-0.5, len(combos) - 0.5)
    ax_dot.invert_yaxis(); [s.set_visible(False) for s in ax_dot.spines.values()]
    sizes = [len(sets[n]) for n in names]
    ax_set.barh(range(len(names)), sizes, color="#888"); ax_set.invert_xaxis(); ax_set.set_ylim(ax_dot.get_ylim())
    ax_set.set_yticks([]); ax_set.set_xlabel("set size", fontsize=6); ax_set.spines[["top", "left", "right"]].set_visible(False); ax_set.tick_params(axis="x", labelsize=6)
    for ext in ["png", "pdf"]: fig.savefig(f"{OUT}/{fname}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    combos.rename("n_cores").reset_index().to_csv(f"{OUT}/{fname}.csv", index=False)
base = {k: S[k] for k in ["CosMx RNA", "CosMx protein", "Xenium RNA"]}
upset({**base, "H&E (any status)": S_any}, "t13_upset_HE_any", f"SAHA v1 donor cores (n={len(cores)}); H&E any status")
upset({**base, "H&E aligned (cell-level)": S_al}, "t13_upset_HE_aligned", f"SAHA v1 donor cores (n={len(cores)}); H&E cell-aligned")
