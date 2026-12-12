"""[2026-11-15: run on the rebuilt cache (cohort 2 CosMx 1K gene-shift bug fixed, see B_ibd/BUGFIX_2026-11-15.md).]
Which cells carry MMP9 in IFN-gamma-high regions, and where those regions sit (health vs disease).

Fields / score: exactly as field_sampling_null.py (Fig 6E round 7): 25 um grid, 75 um Gaussian, score = smoothed
IFN-gamma composite / smoothed cell density, field = score > q95 threshold, 8-connected components >= 4 px.
Thresholds: cohort 1 + cohort 2 from tables/fields_per_section.csv; healthy reference leave-one-donor-out.
Gene set per dataset as in 6E (cohort 1, cohort 2 6K/5K: 16 genes; CosMx 1K: shared 9 genes).

Labels per cell:
  ct_major, ct_minor (finest available), and ct_major_g = ct_major with granulocyte-like cells carved out:
    S100A8/S100A9 on panel (cohort 1, healthy, cohort 2 1K): S100A8+S100A9(+S100A12) >= 3 counts AND
        >= 1 count of CXCR1/CXCR2/CSF3R/FCGR3B/CEACAM8 (whichever are on panel);
    Xenium 5K (no S100A8/9): CXCR1/CXCR2/CSF3R/CEACAM8 >= 1 (background in epithelium ~0.2%);
    cohort 2 CosMx 6K: not assessable (no S100A8/9; receptor background ~30% in every lineage) -> no Gran-like.
MMP9+ = raw count > 0 (sensitivity: >= 2). Counts are raw (raw_genes.parquet, from 00_raw_genes.py).

Item 1a  per section x label x region (field in/out; quintiles of the per-cell continuous score): n, MMP9+ n,
         MMP9 counts, MMP9>=2 n  ->  a_celltype_regions.csv
Item 1b  additive decomposition of the Fig 6F partial r (shared 9 genes, pan-immune + 7 cell-type densities,
         cache log-normalised MMP9): MMP9 field = sum_t field(MMP9 * [label == t]); residualisation is linear so
         r = sum_t r_t with r_t = <resid(a_t), e> / (|resid(a)| |e|). Asserted against the 6F table.
         -> b_decomposition.csv
Item 1d  myeloid cells: per-cell IFN-gamma response = sum of log-normalised STAT1, CXCL9, CXCL10, GBP1, IDO1 (on
         panel). Control: same summary for CTRL (stromal genes, depth/spillover). Region score recomputed from NON-myeloid cells only (no self-inclusion). Per section: response in
         MMP9+ and MMP9- myeloid cells in the top vs bottom quintile of that region score, MMP9+ rate per quintile.
         -> d_myeloid_ifn_response.csv
Item 2   pixel layers. Proxy for all datasets (calibrated on healthy UTAG niches, see run.log):
           lymphoid aggregate = smoothed (B + T/NK) fraction >= 0.4; else mucosa = smoothed epithelial fraction
           >= 0.15; else submucosa/muscle. Sensitivity 0.3 / 0.5 lymphoid threshold.
         Healthy reference additionally with UTAG niches (lymphoid_structure + germinal_center / mucosa +
           epithelial + crypt_adjacent_immune / muscularis_mucosa + submucosa + muscularis_externa), pixel label =
           argmax of smoothed one-hot.  Shares of tissue, field and top-decile-score pixels per layer.
         -> e_layers.csv
Tests are in 02_tests.py.
"""
from __future__ import annotations
import os, sys
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.dirname(HERE)
sys.path.insert(0, f"{B}/scripts"); sys.path.insert(0, f"{B}/threshold_sensitivity"); sys.path.insert(0, f"{B}/field_sampling_null")
import ifng_core as core
import field_sampling_null as fsn

GROUP = fsn.GROUP
REC = ["raw_CXCR1", "raw_CXCR2", "raw_CSF3R", "raw_FCGR3B", "raw_CEACAM8"]
S100 = ["raw_S100A8", "raw_S100A9", "raw_S100A12"]
RESP = ["STAT1", "CXCL9", "CXCL10", "GBP1", "IDO1"]
CTRL = ["PDGFRA", "PDGFRB", "ENG", "WNT5A", "RSPO3", "BMP4", "BMP2"]  # non-IFN, non-myeloid: depth/spillover control
LAYERS = ["lymphoid", "mucosa", "submucosa/muscle"]
UTAG3 = {"lymphoid_structure": "lymphoid", "germinal_center": "lymphoid", "mucosa": "mucosa", "epithelial": "mucosa",
         "crypt_adjacent_immune": "mucosa", "muscularis_mucosa": "submucosa/muscle", "submucosa": "submucosa/muscle",
         "muscularis_externa": "submucosa/muscle"}
T_LYM, T_EPI = 0.4, 0.15


def gran_like(x, ds):
    rec = x[REC].sum(1, min_count=1).fillna(0)
    if ds == "C2_CosMx6K":
        return np.zeros(len(x), bool)
    if x[S100].notna().any(axis=None):
        return ((x[S100].sum(1, min_count=1).fillna(0) >= 3) & (rec >= 1)).to_numpy()
    return (rec >= 1).to_numpy()


def smooth_label(S, w):
    return core.smooth(core.raster(S.ix, S.iy, w.astype(float), S.shape))


def layer_map(S, ct, t_lym=T_LYM):
    d = np.maximum(S.density, 1e-9)
    f_lym = smooth_label(S, np.isin(ct, ["B", "T/NK"])) / d
    f_epi = smooth_label(S, ct == "Epithelial") / d
    return np.where(f_lym >= t_lym, 0, np.where(f_epi >= T_EPI, 1, 2))


def utag_map(S, lab):
    st = np.stack([smooth_label(S, lab == k) for k in LAYERS])
    return np.argmax(st, 0)


def run_section(ds, sec, sub, raw, thr, utag=None):
    sub = sub.reset_index(drop=True); raw = raw.reset_index(drop=True)
    S = core.Section(sub, sec)
    m = S.mask
    G = core.GENESETS[fsn.DS[ds]]["IFNG"]
    score = S.field(G) / np.maximum(S.density, 1e-9)
    fm = fsn.components(m & (score > thr))
    ct = sub.ct_major.astype(str).to_numpy()
    gl = gran_like(raw, ds)
    ctg = np.where(gl, "Gran-like", ct)
    meta = dict(dataset=ds, group=GROUP[ds], section=sec, patient=sub.patient.iloc[0], state=sub.state.iloc[0])
    on = m[S.iy, S.ix]
    inf = fm[S.iy, S.ix]
    sc = score[S.iy, S.ix]
    q = np.full(len(sub), -1)
    q[on] = pd.qcut(sc[on], 5, labels=False, duplicates="drop")
    cnt = raw.raw_MMP9.to_numpy()
    df = pd.DataFrame(dict(ct_major_g=ctg, ct_minor=sub.ct_minor.astype(str).to_numpy(), cnt=cnt, pos=cnt > 0,
                           pos2=cnt >= 2, field=np.where(inf, "in", "out"), quint=q, on=on))
    df = df[df.on]
    a_rows = []
    for level in ("ct_major_g", "ct_minor"):
        for region_col in ("field", "quint"):
            g = df.groupby([region_col, level]).agg(n=("cnt", "size"), n_pos=("pos", "sum"), counts=("cnt", "sum"),
                                                    n_pos2=("pos2", "sum")).reset_index()
            g = g.rename(columns={region_col: "region", level: "label"})
            g["region"] = (g.region.map(lambda v: f"Q{v + 1}") if region_col == "quint" else "field_" + g.region)
            a_rows.append(g.assign(level=level, **meta))
    a = pd.concat(a_rows)

    # ---- 1b decomposition of the 6F partial r ----
    b_rows = []
    if S.n_cells >= 500 and m.sum() >= 200:
        Q = core.basis([S.field(core.PAN)[m]] + S.ct_fields(core.CT_COVARS))
        e = core.resid(S.field(core.GENESETS["shared1k"]["IFNG"])[m], Q)
        mm = sub.MMP9.to_numpy(float)
        a_all = core.resid(core.smooth(core.raster(S.ix, S.iy, mm, S.shape))[m], Q)
        denom = np.linalg.norm(a_all) * np.linalg.norm(e)
        r_tot = float(a_all @ e / denom)
        for t in np.unique(ctg):
            at = core.resid(core.smooth(core.raster(S.ix, S.iy, mm * (ctg == t), S.shape))[m], Q)
            b_rows.append(dict(meta, label=t, r_contrib=float(at @ e / denom), r_total=r_tot,
                               mmp9_lognorm_share=float(mm[ctg == t].sum() / mm.sum()), n_cells=int((ctg == t).sum())))
        assert abs(sum(r["r_contrib"] for r in b_rows) - r_tot) < 1e-8

    # ---- 1d myeloid IFN response, region score from non-myeloid cells ----
    my = ct == "Myeloid"
    resp_genes = [g for g in RESP if g in sub.columns]
    w_nm = sub[[g for g in G if g in sub.columns]].sum(1).to_numpy(float) * ~my
    s_nm = (core.smooth(core.raster(S.ix, S.iy, w_nm, S.shape)) /
            np.maximum(core.smooth(core.raster(S.ix, S.iy, (~my).astype(float), S.shape)), 1e-9))
    d_row = dict(meta, resp_genes=",".join(resp_genes), n_myeloid=int((my & on).sum()))
    sel = my & on
    if sel.sum() >= 100:
        v = s_nm[S.iy[sel], S.ix[sel]]
        qq = pd.qcut(v, 5, labels=False, duplicates="drop")
        resp = sub.loc[sel, resp_genes].sum(1).to_numpy()
        ctrl = sub.loc[sel, [g for g in CTRL if g in sub.columns]].sum(1).to_numpy()
        pos = cnt[sel] > 0
        fin = inf[sel]
        for k in range(5):
            d_row[f"mmp9pos_rate_Q{k + 1}"] = pos[qq == k].mean() if (qq == k).any() else np.nan
        for lab, mask in (("pos", pos), ("neg", ~pos)):
            for nmq, qk in (("Q5", qq == 4), ("Q1", qq == 0)):
                s = mask & qk
                d_row[f"resp_{lab}_{nmq}"] = resp[s].mean() if s.sum() >= 10 else np.nan
                d_row[f"n_{lab}_{nmq}"] = int(s.sum())
                d_row[f"ctrl_{lab}_{nmq}"] = ctrl[s].mean() if s.sum() >= 10 else np.nan
            for nmf, fk in (("in", fin), ("out", ~fin)):
                s = mask & fk
                d_row[f"resp_{lab}_field_{nmf}"] = resp[s].mean() if s.sum() >= 10 else np.nan
                d_row[f"n_{lab}_field_{nmf}"] = int(s.sum())

    # ---- 2 layers ----
    e_rows = []
    top = m & (score >= np.quantile(score[m], 0.9))
    maps = {f"proxy_{t}": layer_map(S, ct, t) for t in (0.3, T_LYM, 0.5)}
    if utag is not None:
        maps["UTAG"] = utag_map(S, utag)
    for src, L in maps.items():
        row = dict(meta, source=src, frac_field=fm.sum() / m.sum(), n_field_px=int(fm.sum()), n_tissue_px=int(m.sum()))
        for k, nmk in enumerate(LAYERS):
            row[f"tissue_{nmk}"] = (L[m] == k).mean()
            row[f"field_{nmk}"] = (L[fm] == k).mean() if fm.any() else np.nan
            row[f"top10_{nmk}"] = (L[top] == k).mean()
        if utag is not None and src != "UTAG":
            row["agree_with_UTAG"] = (L[m] == maps["UTAG"][m]).mean()
        e_rows.append(row)
    return a, b_rows, d_row, e_rows


if __name__ == "__main__":
    fs = pd.read_csv(f"{B}/tables/fields_per_section.csv")
    fs = fs[fs.q == fsn.Q].set_index(["dataset", "section"]).threshold
    lodo = fsn.lodo_thresholds()
    raw_all = pd.read_parquet(f"{HERE}/raw_genes.parquet")
    u = pd.read_csv(f"{B}/../../Across-GI/utag_niche_analysis/predicted_UTAG_niches_15sec.csv")
    u = u[u.organ == "ILE"].reset_index(drop=True)
    A, Bd, D, E = [], [], [], []
    for ds in fsn.DS:
        d = pd.read_parquet(f"{B}/cache/{ds}.parquet")
        raw = raw_all[raw_all.dataset == ds].reset_index(drop=True)
        assert (raw.cell.to_numpy() == d.cell.to_numpy()).all()
        if ds == "SAHA_H_CosMx1K":  # UTAG rows are in cache order (coordinates verified equal)
            assert np.allclose(u.coord_x * 0.1203, d.x_um)
            d["utag"] = u.predicted_niche.map(UTAG3).to_numpy()
        gl = gran_like(raw, ds)
        print(f"{ds}: gran-like {gl.mean():.4f} of cells; by ct_major:",
              pd.Series(gl).groupby(d.ct_major.to_numpy()).mean().round(4).to_dict(), flush=True)
        for sec, idx in d.groupby("section", sort=False).groups.items():
            sub, rw = d.loc[idx], raw.loc[idx]
            thr = lodo[sec] if ds == "SAHA_H_CosMx1K" else fs.loc[(ds, sec)]
            a, b, dr, e = run_section(ds, sec, sub, rw, thr, sub.utag.to_numpy() if "utag" in sub else None)
            A.append(a); Bd += b; D.append(dr); E += e
    a = pd.concat(A); b = pd.DataFrame(Bd); dd = pd.DataFrame(D); e = pd.DataFrame(E)
    # regression check: decomposition total = Fig 6F partial r
    ref = pd.read_csv(f"{B}/tables/field_axes_per_section_perm1000.csv")
    ref = ref[(ref.anchor == "MMP9") & (ref.subset == "all") & (ref.geneset == "shared1k") &
              (ref.covars == "pan+composition")].set_index(["dataset", "section"]).partial_r_real
    tot = b.groupby(["dataset", "section"]).r_total.first()
    j = tot.to_frame().join(ref, how="inner")
    print(f"decomposition total vs 6F partial r: n={len(j)}, max |diff| = {np.abs(j.r_total - j.partial_r_real).max():.2e}")
    assert np.allclose(j.r_total, j.partial_r_real, atol=1e-6)
    # regression check: fields reproduce field_sampling_null
    fr = pd.read_csv(f"{B}/field_sampling_null/per_section.csv").set_index("section").frac_field
    ff = e[e.source == f"proxy_{T_LYM}"].set_index("section").frac_field
    assert np.allclose(ff.loc[fr.index], fr), "fields do not reproduce field_sampling_null"
    print("fields reproduce field_sampling_null: OK")
    a.to_csv(f"{HERE}/a_celltype_regions.csv", index=False)
    b.to_csv(f"{HERE}/b_decomposition.csv", index=False)
    dd.to_csv(f"{HERE}/d_myeloid_ifn_response.csv", index=False)
    e.to_csv(f"{HERE}/e_layers.csv", index=False)
    print("UTAG vs proxy agreement (healthy, per section):")
    print(e[e.agree_with_UTAG.notna()].groupby("source").agree_with_UTAG.describe().round(3).to_string())
