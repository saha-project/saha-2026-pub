"""Shared pieces: release-table reader, Insitutype-style supervised classifier, lineage/CL maps, markers.

Classifier = supervised Insitutype likelihood (Danaher et al. 2022) with a multinomial over panel genes:
  loglik_ik = sum_g x_ig log((1 - eps_i) p_kg + eps_i / G)
eps_i = negative-probe background share of cell i (per-probe negprobe mean x G / nCount, capped 0.5).
Two additions for scRNA -> CosMx transfer: (1) per-gene platform efficiency, re-estimated from expected vs observed
counts (3 rounds, clipped 0.05-20); (2) the cell-type prior is fitted by EM on the acquisition (flat start).
Posterior = softmax(loglik + log prior). Broad posterior = sum of fine posteriors within a lineage.
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import re
import numpy as np, pandas as pd, scipy.sparse as sp, zarr
from anndata.io import read_elem

R = f"{SAHA_DATA_DIR}/release_v1"
P = f"{SAHA_DATA_DIR}/analysis/M_reannot"


def read_table(record, sid):
    g = zarr.open(f"{R}/{record}/{sid}.zarr/tables/table", mode="r")
    obs = read_elem(g["obs"])
    var = read_elem(g["var"])
    X = read_elem(g["X"])
    X = sp.csr_matrix(X)
    ctrl = read_elem(g["obsm"]["control_probes"]) if "obsm" in g and "control_probes" in g["obsm"] else None
    return obs, var.index.astype(str).values, X, ctrl


# ---------------------------------------------------------------- lineage + CL for reference (TS) and release labels
# Broad lineage vocabulary (one hierarchy across organs). CL ids for the lineage level.
LINEAGE_CL = {"Epithelial": "CL:0000066", "Hepatocyte": "CL:0000182", "Endocrine": "CL:0000163",
              "Endothelial": "CL:0000115", "Stromal": "CL:0000499", "T/NK": "CL:0000084|CL:0000623",
              "B": "CL:0000236", "Plasma": "CL:0000786", "Myeloid": "CL:0000766", "Mast": "CL:0000097",
              "Granulocyte": "CL:0000094", "Erythroid": "CL:0000764", "Megakaryocyte": "CL:0000556",
              "HSPC": "CL:0008001", "Glia/Neural": "CL:0002319", "Unresolved": ""}

# ordered regex rules over the TS cell_type name -> lineage
TS_LINEAGE = [
    (r"plasma|plasmablast", "Plasma"),
    (r"\bB cell|naive B|memory B|B cell|pro-B|pre-B|precursor B|transitional", "B"),
    # \bT: "mast cell", "tuft cell", "goblet cell", "myofibroblast cell" end in "t cell" (fixed 2026-11-23)
    (r"\bT cell|thymocyte|\bNK|natural killer|innate lymphoid|ILC|T-helper|regulatory T", "T/NK"),
    (r"mast", "Mast"),
    (r"neutrophil|granulocyte|basophil|eosinophil|myelocyte|promyelocyte", "Granulocyte"),
    (r"erythro|reticulocyte|normoblast", "Erythroid"),
    (r"megakaryocyte|platelet", "Megakaryocyte"),
    (r"crypt stem cell", "Epithelial"),  # intestinal crypt stem cell is not an HSPC (fixed 2026-11-23)
    (r"hematopoietic|progenitor|stem cell|common myeloid|CD34", "HSPC"),
    (r"monocyte|macrophage|dendritic|Kupffer|myeloid|Langerhans|microglia", "Myeloid"),
    (r"hepatocyte", "Hepatocyte"),
    (r"type [AB] pancreatic|pancreatic [AD] cell|pancreatic PP cell|alpha cell|beta cell|delta cell|PP cell|gamma cell|endocrine|enterochromaffin|islet", "Endocrine"),  # "pancreatic A cell", "enterochromaffin-like cell" added 2026-11-23
    (r"endothelial|lymphatic", "Endothelial"),
    (r"fibroblast|stromal|smooth muscle|pericyte|stellate|mesenchymal|reticular|myofibroblast|adipocyte|mesothelial", "Stromal"),
    (r"Schwann|glial|neuron", "Glia/Neural"),
    (r"epithelial|acinar|duct|cholangiocyte|enterocyte|goblet|colonocyte|tuft|paneth|keratinocyte|basal|transit", "Epithelial"),
]


def ts_lineage(name):
    for pat, lin in TS_LINEAGE:
        if re.search(pat, name, flags=re.I):
            return lin
    return "Unresolved"


# Marker sets for the independent marker-score label (panel-intersected at use)
MARKERS = {
    "T/NK": ["CD3E", "CD3D", "CD3G", "CD2", "TRAC", "CD247", "IL7R", "CD8A", "CD4", "GZMA", "NKG7", "GNLY", "CCL5"],
    "B": ["MS4A1", "CD19", "CD79B", "PAX5", "BANK1", "CD22", "FCRL1", "CR2", "IGHD", "TCL1A"],
    "Plasma": ["JCHAIN", "MZB1", "IGKC", "IGHA1", "IGHG1", "IGHG2", "IGHM", "XBP1", "TNFRSF17", "PRDM1", "DERL3"],
    "Myeloid": ["CD68", "CD163", "CD14", "LYZ", "C1QA", "C1QB", "C1QC", "CSF1R", "FCGR3A", "ITGAX", "MRC1", "MARCO", "CD1C", "CLEC9A"],
    "Granulocyte": ["S100A8", "S100A9", "CSF3R", "FCGR3B", "MPO", "ELANE", "LTF", "CAMP", "CXCR2"],
    "Erythroid": ["HBB", "HBA1", "HBA2", "HBD", "GYPA", "ALAS2", "SLC4A1", "CA1"],
    "Megakaryocyte": ["PF4", "PPBP", "ITGA2B", "GP9", "GP1BA"],
    "HSPC": ["CD34", "KIT", "PROM1", "CRHBP", "SPINK2"],
    "Mast": ["TPSAB1", "TPSB2", "CPA3", "KIT", "MS4A2", "HDC"],
    "Endothelial": ["PECAM1", "VWF", "CDH5", "KDR", "FLT1", "PLVAP", "LYVE1", "STAB2", "CLDN5", "ENG"],
    "Stromal": ["COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "PDGFRB", "PDGFRA", "ACTA2", "MYH11", "DES", "TAGLN", "RGS5", "CXCL12", "CCL19", "CCL21"],
    "Hepatocyte": ["ALB", "APOA1", "APOB", "APOC3", "CYP3A4", "CYP2E1", "HP", "FGB", "FGA", "TF", "SERPINA1", "AHSG"],
    "Epithelial": ["EPCAM", "KRT8", "KRT18", "KRT19", "KRT7", "CFTR", "SOX9", "CPA1", "PRSS1", "CELA3A", "CTRB1", "PNLIP", "CEL", "SPINK1"],
    "Endocrine": ["INS", "GCG", "SST", "PPY", "CHGA", "CHGB", "TTR", "PCSK1", "SCG5", "IAPP"],
}


def marker_label(X, genes, lineages):
    """argmax of mean counts per marker gene over lineage sets (only lineages present in the reference); ties/zero -> Unresolved."""
    gi = {g: i for i, g in enumerate(genes)}
    labs = [l for l in lineages if l in MARKERS and sum(g in gi for g in MARKERS[l]) >= 2]
    S = np.zeros((X.shape[0], len(labs)))
    for j, l in enumerate(labs):
        idx = [gi[g] for g in MARKERS[l] if g in gi]
        S[:, j] = np.asarray(X[:, idx].sum(1)).ravel() / len(idx)
    top = S.argmax(1)
    srt = np.sort(S, 1)
    lab = np.array(labs, dtype=object)[top]
    lab[(srt[:, -1] == 0) | (srt[:, -1] == srt[:, -2])] = "Unresolved"
    return lab


# ---------------------------------------------------------------- classifier
# protocol-sensitive transcripts (nuclear lncRNA, ribosomal, mitochondrial, merged probes) never enter the likelihood
EXCLUDE = re.compile(r"^(MALAT1|NEAT1|RP[LS]\d+[AXY]?\d*|MT-.*|MHC I|EIF5A/L1)$")

def loglik(X, eps, logP_fn, K, chunk=50_000):
    """X csr (n x G). Returns n x K log-likelihood (multinomial, background-mixed)."""
    n = X.shape[0]
    out = np.zeros((n, K))
    for s in range(0, n, chunk):
        Xc = X[s:s + chunk].tocoo()
        e = eps[s:s + chunk][Xc.row]
        for k in range(K):
            v = Xc.data * logP_fn(k, Xc.col, e)
            out[s:s + chunk, k] = np.bincount(Xc.row, weights=v, minlength=min(chunk, n - s))
    return out


def informative_genes(X, genes, prof, lin_of, n_lin=25, n_type=10, min_frac=2e-4, artifact_ratio=10):
    """Reference-specific genes (lineage-level, then type-within-lineage), minus genes whose share of the acquisition's
    counts is > artifact_ratio x their highest reference share (off-target / high-background probes, e.g. POU5F1 in liver)."""
    common = [g for g in genes if g in prof.columns and prof[g].sum() > 0 and not EXCLUDE.match(g)]
    P0 = prof[common]
    P0 = P0.div(P0.sum(1), axis=0)
    lins = pd.Series(lin_of).reindex(P0.index)
    L = P0.groupby(lins.values).mean()
    sel = set()
    for l in L.index:
        others = L.drop(index=l).max(0) if len(L) > 1 else 0
        sc = np.log2((L.loc[l] + 1e-5) / (others + 1e-5))
        sel |= set(sc[(sc >= 1) & (L.loc[l] >= min_frac)].sort_values(ascending=False).index[:n_lin])
    for t in P0.index:
        same = P0[(lins == lins[t]).values].drop(index=t)
        if len(same) == 0:
            continue
        sc = np.log2((P0.loc[t] + 1e-5) / (same.max(0) + 1e-5))
        sel |= set(sc[(sc >= 1) & (P0.loc[t] >= min_frac)].sort_values(ascending=False).index[:n_type])
    gi = pd.Index(genes).get_indexer(common)
    f = np.asarray(X[:, gi].sum(0)).ravel()
    f = pd.Series(f / f.sum(), index=common)
    art = set(f[(f > artifact_ratio * P0.max(0)) & (f > 1e-3)].index)
    return [g for g in common if g in sel and g not in art], sorted(art)


AMBIENT_GRID = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6)


def cluster_efficiency(Xs, tot, P0, n_clusters=40, n_iter=50, seed=0):
    """Per-gene platform efficiency estimated at the cluster level (RCTD-style platform effect, but fitted against many
    cluster pseudobulks rather than one bulk): k-means clusters on log-normalised PCA; each cluster pseudobulk is fitted
    as a non-negative mixture of reference profiles; eff_g is updated from observed / predicted with every cluster
    weighted equally (so the dominant tissue class cannot drive the gene factors on its own). Alternates n_iter times."""
    from scipy.optimize import nnls
    from sklearn.decomposition import TruncatedSVD
    from sklearn.cluster import MiniBatchKMeans
    keep = tot >= 20
    n_clusters = min(n_clusters, int(keep.sum()) // 100)
    if n_clusters < 5:                       # too few cells to fit a platform effect: use the reference as is
        return np.ones(P0.shape[1]), None, None
    Xn = sp.diags(1 / np.maximum(tot, 1)) @ Xs
    Xn.data = np.log1p(Xn.data * 100)
    Z = TruncatedSVD(30, random_state=seed).fit_transform(Xn[keep])
    lab = MiniBatchKMeans(n_clusters, random_state=seed, n_init=3, batch_size=10_000).fit_predict(Z)
    B = np.stack([np.asarray(Xs[np.where(keep)[0][lab == c]].sum(0)).ravel() for c in range(n_clusters)])
    B = (B + 0.5) / (B + 0.5).sum(1, keepdims=True)
    eff = np.ones(P0.shape[1])
    for _ in range(n_iter):
        Pk = P0 * eff
        Pk /= Pk.sum(1, keepdims=True)
        W = np.stack([nnls(Pk.T, B[c])[0] for c in range(n_clusters)])
        W /= np.maximum(W.sum(1, keepdims=True), 1e-12)
        pred = W @ Pk
        eff = eff * np.sqrt(np.clip(B.sum(0) / pred.sum(0), 0.05, 20))    # damped update
        eff = np.clip(eff / np.median(eff), 0.02, 50)
    return eff, W, lab


def classify(X, genes, prof, bg_per_gene, n_eff=1, n_em=25, floor=1e-5, use_genes=None):
    """X: csr counts; prof: DataFrame types x genes (proportions); bg_per_gene: per-cell background counts per gene.
    use_genes: restrict the likelihood to these genes (informative_genes); default all shared genes.
    n_eff: 1 = estimate the platform efficiency with cluster_efficiency, 0 = use reference profiles as they are."""
    common = [g for g in genes if g in prof.columns and prof[g].sum() > 0 and not EXCLUDE.match(g)
              and (use_genes is None or g in set(use_genes))]
    gi = pd.Index(genes).get_indexer(common)
    Xs = X[:, gi].tocsr()
    G = len(common)
    P0 = prof[common].values + floor
    P0 = P0 / P0.sum(1, keepdims=True)
    tot = np.asarray(Xs.sum(1)).ravel().astype(float)
    eps = np.clip(bg_per_gene * G / np.maximum(tot, 1), 0, 0.3)
    K = P0.shape[0]
    eff = cluster_efficiency(Xs, tot, P0)[0] if n_eff else np.ones(G)
    Pk = P0 * eff
    Pk = Pk / Pk.sum(1, keepdims=True)
    # ambient / segmentation-spillover share a: transcripts drawn from the acquisition-average profile (e.g. Ig
    # spillover from plasma cells). Fixed per acquisition, chosen by marginal likelihood on a 30k-cell subsample.
    amb = np.asarray(Xs.sum(0)).ravel() + 0.5
    amb = amb / amb.sum()
    sub = np.random.default_rng(0).choice(Xs.shape[0], min(30_000, Xs.shape[0]), replace=False)
    ml = {}
    for a_ in AMBIENT_GRID:
        Ls = loglik(Xs[sub], eps[sub], lambda k, cols, e: np.log(np.maximum(1 - e - a_, 0.05) * Pk[k, cols] + e / G + a_ * amb[cols]), K)
        m = Ls.max(1, keepdims=True)
        ml[a_] = float((m.ravel() + np.log(np.exp(Ls - m).mean(1))).sum())
    a = max(ml, key=ml.get)
    classify.last_ambient = (a, ml)
    L = loglik(Xs, eps, lambda k, cols, e: np.log(np.maximum(1 - e - a, 0.05) * Pk[k, cols] + e / G + a * amb[cols]), K)
    prior = np.full(K, 1 / K)
    for _ in range(n_em):
        lp = L + np.log(prior)
        lp -= lp.max(1, keepdims=True)
        post = np.exp(lp)
        post /= post.sum(1, keepdims=True)
        prior = np.maximum(post.mean(0), 1e-4)
        prior /= prior.sum()
    return post, prior, pd.Series(eff, index=common), common


def summarize_post(post, types, lin_of_type):
    types = np.asarray(types)
    k1 = post.argmax(1)
    s = np.sort(post, 1)
    lins = sorted(set(lin_of_type[t] for t in types))
    B = np.stack([post[:, [lin_of_type[t] == l for t in types]].sum(1) for l in lins], 1)
    b1 = B.argmax(1)
    bs = np.sort(B, 1)
    return pd.DataFrame({"label_fine": types[k1], "post_fine": s[:, -1], "margin_fine": s[:, -1] - s[:, -2],
                         "label_broad": np.array(lins)[b1], "post_broad": bs[:, -1],
                         "margin_broad": bs[:, -1] - (bs[:, -2] if B.shape[1] > 1 else 0)})


# ---------------------------------------------------------------- release (old) labels -> lineage
def old_lineage(s):
    s = str(s)
    rules = [(r"plasma", "Plasma"), (r"Lymphoid-B|^B[-.\s]|B[-.]cell|B-LN|naive.?B|memory.?B|GC.?B|\bB$", "B"),
             (r"Lymphoid-T|T[-.]cell|\bNK|CD4|CD8|Treg|ILC|gdT|Tfh|^T[-.\s]|\bT$", "T/NK"),
             (r"mast", "Mast"), (r"neutro|granulo", "Granulocyte"), (r"erythro", "Erythroid"),
             (r"hepatocyte|^Hep", "Hepatocyte"), (r"alpha|beta|delta|endocrine|EEC|islet", "Endocrine"),
             (r"Myeloid|macro|mono|dendritic|\bDC|kupffer", "Myeloid"), (r"endothel|LSEC", "Endothelial"),
             (r"Stromal|fibro|smooth|stellate|pericyte|mesench|FDC|FRC|myocyte", "Stromal"),
             (r"glia|neur", "Glia/Neural"), (r"epithel|acinar|duct|cholang|enterocyte|colonocyte|goblet", "Epithelial")]
    for p, l in rules:
        if re.search(p, s, flags=re.I):
            return l
    return "Unresolved"


# ---------------------------------------------------------------- reference per organ (with documented edits)
DROP = {"lymph_node": ["CD4-positive, alpha-beta thymocyte", "CD8-positive, alpha-beta thymocyte"]}   # thymocytes are not LN cells
BORROW = {"bone_marrow": ("lymph_node", ["endothelial cell", "stromal cell"])}  # TS marrow is aspirate: no stroma/vessels


def get_ref(organ):
    rc = pd.read_csv(f"{P}/refs/ref_celltypes.csv")
    prof = pd.read_csv(f"{P}/refs/profiles_{organ}.csv", index_col=0).drop(index=DROP.get(organ, []), errors="ignore")
    r = rc[(rc.ref == organ) & rc.cell_type.isin(prof.index)]
    if organ in BORROW:
        src, types = BORROW[organ]
        prof = pd.concat([prof, pd.read_csv(f"{P}/refs/profiles_{src}.csv", index_col=0).loc[types]])
        r = pd.concat([r, rc[(rc.ref == src) & rc.cell_type.isin(types)].assign(ref=organ, source=lambda x: x.source + " (borrowed)")])
    r = r.assign(lineage=r.cell_type.map(ts_lineage)).set_index("cell_type")
    return prof, r.lineage.to_dict(), r.CL.to_dict(), r.reset_index()


if __name__ == "__main__":  # self-check: simulated 3-type multinomial at CosMx-like depth, with a platform gene bias
    rng = np.random.default_rng(0)
    G, n = 300, 6000
    prof = pd.DataFrame(rng.dirichlet(np.full(G, 0.3), 3), index=["a", "b", "c"], columns=[f"g{i}" for i in range(G)])
    truth = rng.choice(3, n, p=[0.7, 0.2, 0.1])
    bias = np.exp(rng.normal(0, 0.7, G))
    Pt = prof.values * bias
    Pt /= Pt.sum(1, keepdims=True)
    mix = 0.8 * Pt[truth] + 0.2 * (Pt[truth].mean(0))      # 20% ambient spillover
    X = sp.csr_matrix(np.stack([rng.multinomial(50, m / m.sum()) for m in mix]))
    post, prior, eff, _ = classify(X, prof.columns.values, prof, np.zeros(n))
    acc = (post.argmax(1) == truth).mean()
    print("acc", acc, "prior", prior.round(2), "eff~bias rho", pd.Series(eff.values).corr(pd.Series(bias), method="spearman"))
    print("ambient chosen", classify.last_ambient[0])
    assert acc > 0.9 and abs(prior[0] - 0.7) < 0.05 and classify.last_ambient[0] in (0.1, 0.2, 0.3)
    assert old_lineage("B-LN3") == "B" and old_lineage("Lymphoid-T") == "T/NK" and old_lineage("epithelial-stomach-03") == "Epithelial"
    assert ts_lineage("naive B cell") == "B" and ts_lineage("plasma cell") == "Plasma" and ts_lineage("type B pancreatic cell") == "Endocrine"
    for name, lin in [("mast cell", "Mast"), ("tuft cell of colon", "Epithelial"), ("large intestine goblet cell", "Epithelial"),
                      ("myofibroblast cell", "Stromal"), ("pancreatic A cell", "Endocrine"), ("enterochromaffin-like cell", "Endocrine"),
                      ("intestinal crypt stem cell of colon", "Epithelial"), ("CD8-positive, alpha-beta T cell", "T/NK"),
                      ("mature NK T cell", "T/NK"), ("gamma-delta T cell", "T/NK"), ("hematopoietic stem cell", "HSPC")]:
        assert ts_lineage(name) == lin, (name, ts_lineage(name), lin)
