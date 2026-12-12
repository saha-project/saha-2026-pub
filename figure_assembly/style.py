"""Shared style for every SAHA resource figure (v3). Import this; do not redefine colours per figure.

Rule: draw each regenerated panel at its FINAL printed size (panel_fig(w_mm, h_mm)) so point sizes are true.
Body text >= 7 pt, minimum 6 pt for dense tick labels. Sentence case. No raw column keys in labels.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MM = 1 / 25.4
PAGE_W_MM = 174          # Cell full width
COL_W_MM = 85            # Cell single column

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "pdf.fonttype": 42, "svg.fonttype": "none",
    "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5, "legend.frameon": False, "axes.titleweight": "normal",
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "lines.linewidth": 1.0, "savefig.dpi": 600, "figure.dpi": 150,
})

# ---- organs (preprint Fig 1e order) --------------------------------------------------------------------
ORGANS = ["APE", "ILE", "COL", "STO", "LIV", "PANC", "PROS", "LN", "BM", "REC"]
ORGAN_NAME = {"APE": "appendix", "ILE": "ileum", "COL": "colon", "STO": "stomach", "LIV": "liver",
              "PANC": "pancreas", "PROS": "prostate", "LN": "lymph node", "BM": "bone marrow", "REC": "rectum"}
ORGAN_COL = {"APE": "#8c2d04", "ILE": "#238b8b", "COL": "#253494", "STO": "#d95f0e", "LIV": "#b8a01e",
             "PANC": "#6a1b4d", "PROS": "#1b5e20", "LN": "#8c6d46", "BM": "#a50f15", "REC": "#7570b3"}
# r7: LN was teal #3e7c8c (too close to ILE); ochre-brown #8c6d46 has CIEDE2000 >= 10 to every other organ
# under normal, deutan, protan and tritan simulation
ORGAN_COL.update({v: ORGAN_COL[k] for k, v in ORGAN_NAME.items()})  # lookup by full name too

# ---- lineages (one map for every RNA / protein / MaxFuse label) --------------------------------------
LINEAGE_COL = {
    "Endothelial": "#e6862e", "Epithelial": "#2f6eb5", "Erythroid": "#e8d33f", "Immune-Other": "#b8b8b8",
    "Lymphoid-B": "#f2a6c8", "Lymphoid-DC": "#8cc152", "Lymphoid-Other": "#45c1d1", "Lymphoid-Plasma": "#7b7b9e",
    "Lymphoid-T": "#8c4a3a", "Mesenchymal-Stromal": "#2e9e5b", "Mixed": "#d6d6d6", "Myeloid": "#c9302c",
    "Neuronal-Glial": "#8e6bbf", "Stem": "#e377c2", "None": "#eeeeee",
}
# IBD integration major types -> same hues
LINEAGE_COL.update({"B": LINEAGE_COL["Lymphoid-B"], "Plasma": LINEAGE_COL["Lymphoid-Plasma"],
                    "T/NK": LINEAGE_COL["Lymphoid-T"], "Mesenchymal": LINEAGE_COL["Mesenchymal-Stromal"],
                    "Neuron": LINEAGE_COL["Neuronal-Glial"], "Unknown": LINEAGE_COL["Mixed"]})

# ---- platforms: CosMx = blues, Xenium = oranges, protein = grey --------------------------------------
PLATFORM_COL = {"CosMx 1K": "#6baed6", "CosMx 6K": "#2171b5", "CosMx WTx": "#08306b",
                "Xenium 377": "#fdae6b", "Xenium 5K": "#e6550d", "Xenium Colon": "#a63603",
                "CosMx protein": "#737373", "H&E": "#c51b8a"}
COSMX, XENIUM = PLATFORM_COL["CosMx 6K"], PLATFORM_COL["Xenium 5K"]
# r7 colour roles: blue/orange above mean CosMx/Xenium ONLY. Method conditions use the neutral METHOD_COL;
# signed per-gene offsets and other two-sided splits use the purple/green OFFSET_COL pair.
METHOD_COL = {"WTx re-seed": "#3b3b3b", "1K subset": "#8c8c8c", "random 1K": "#cfcfcf"}
OFFSET_COL = {"neg": "#7b3294", "pos": "#008837"}  # e.g. log2 Xenium/CosMx < -2 / > +2
# one diverging and one sequential colormap for the whole manuscript
DIV_CMAP = "RdBu_r"
SEQ_CMAP = "viridis"

# ---- depth-tier slides, cohorts, disease state -------------------------------------------------------
SLIDE_COL = {"A2": "#4d4d4d", "A3": "#c2a5cf"}
COHORT_COL = {"cohort 1": "#b2182b", "cohort 2": "#2166ac", "healthy reference": "#1b7837"}
STATE_COL = {"Healthy": "#1b7837", "Non-inflamed": "#92c5de", "Inflamed": "#d6604d", "IBD": "#b2182b"}
NEUTRAL, ACCENT, NULL = "#3b3b3b", "#c0392b", "#9e9e9e"


def panel_fig(w_mm, h_mm, **kw):
    """Figure sized to its final printed slot."""
    return plt.subplots(figsize=(w_mm * MM, h_mm * MM), **kw)


def clean(label):
    """Sentence-case a raw key: 'WTx_all_genes' -> 'WTx all genes'. Keeps gene/platform capitals."""
    s = str(label).replace("_", " ").strip()
    return s[:1] + s[1:] if s[:2].isupper() else s[:1].lower() + s[1:]
