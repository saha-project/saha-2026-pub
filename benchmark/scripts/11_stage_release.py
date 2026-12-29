"""Stage the depth-tier benchmark for release with v2-preview (2026-11-22). Copies only; sources are read-only.

Output: release_staging/benchmark_release/
  cells.parquet          one row per benchmark cell; ids that join to the v2-preview SpatialData tables
  splits.json            folds (slide-held-out, patient-disjoint)
  results/               per-gene / per-marker / per-type metrics and noise ceilings behind Figure 7 and S10
  scripts/               the code that produced everything above
  README.md, MANIFEST.tsv (sha256, bytes)
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import glob, hashlib, json, os, shutil, numpy as np, pandas as pd, anndata as ad

B = f"{SAHA_DATA_DIR}/analysis/I_depth_benchmark"
EX = f"{SAHA_DATA_DIR}/release_v2/export"
O = f"{B}/release_staging/benchmark_release"   # supersedes release_staging/benchmark, which still holds embeddings
for sub in ("results", "scripts"):
    os.makedirs(f"{O}/{sub}", exist_ok=True)

c = pd.read_parquet(f"{B}/out/cells.parquet")
ids = []


def release_core(k):
    """benchmark core_id -> release obs['donor_core']: A2_n -> PROS_A2_n; A3_gcNN -> PROS_A3_geoNN (same numbering); outside cores -> None"""
    k = str(k)
    if k.endswith("none"):
        return None
    sl, n = k.split("_", 1)
    return f"PROS_{sl}_geo{n[2:]}" if n.startswith("gc") else f"PROS_{sl}_{n}"


assert release_core("A2_14") == "PROS_A2_14" and release_core("A3_gc07") == "PROS_A3_geo07" and release_core("A3_none") is None
for s in ["A2", "A3"]:
    r = ad.read_zarr(f"{EX}/SAHA_CosMx_PROS_{s}.zarr/tables/rna")
    p = ad.read_zarr(f"{EX}/SAHA_CosMx_PROS_{s}.zarr/tables/protein")
    ro = r.obs[["cell"]].astype(str).copy(); ro.index = [f"{s}_{x}" for x in ro.cell]
    pc = p.obs["cell"].astype(str).values
    cs = c[c.slide == s]
    prt = cs.prt_index
    ok = prt.notna() & prt.lt(len(pc))
    ids.append(pd.DataFrame({"rna_obs_cell": ro.cell.reindex(cs.index).values, "donor_core": cs.core_id.map(release_core).values,
                             "protein_obs_cell": np.where(ok, pc[prt.fillna(0).astype(int).clip(0, len(pc) - 1)], None)}, index=cs.index))
ids = pd.concat(ids)
assert ids.rna_obs_cell.notna().all(), "benchmark cell missing from the release rna table"
he = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{B}/out/he_embed/he_index_shard*of08.csv.gz"))], ignore_index=True)
he = he.set_index("rna_cell")
out = c[["slide", "x_um", "y_um", "ref_type", "ref_state", "has_protein_match", "dist_um"]].join(ids)
out = out.join(he[["svs_x_ref", "svs_y_ref", "on_tissue"]])
out["on_tissue"] = out.on_tissue.fillna(False).astype(bool)
out = out.rename(columns={"ref_type": "cell_type", "ref_state": "cell_state", "dist_um": "protein_match_dist_um",
                          "svs_x_ref": "he_x_px", "svs_y_ref": "he_y_px"})
out.index.name = "cell_id"
out.reset_index().to_parquet(f"{O}/cells.parquet", index=False)
print("cells", len(out), "| with protein", int(out.protein_obs_cell.notna().sum()), "| on tissue", int(out.on_tissue.sum()), flush=True)

# ponytail: H&E embeddings are not redistributed (gated model terms); users regenerate them with scripts/03c_embed.py
shutil.copy(f"{B}/out/splits.json", f"{O}/splits.json")
for src, dst in [("t1/per_gene.csv", "t1_panel_to_wtx_per_gene.csv"), ("t1/summary.csv", "t1_summary.csv"),
                 ("t2/metrics_per_marker.csv", "t2_rna_to_protein_per_marker.csv"), ("t2/summary.csv", "t2_summary.csv"),
                 ("t3/celltype_summary.csv", "t3_he_celltype_encoders.csv"), ("t3/celltype_per_type.csv", "t3_he_celltype_encoders_per_type.csv"),
                 ("t3/expr_per_gene.csv", "t3_he_expr_encoders_per_gene.csv"),
                 ("t3_controls/celltype_summary.csv", "t3_he_celltype_controls.csv"), ("t3_controls/celltype_per_type.csv", "t3_he_celltype_controls_per_type.csv"),
                 ("t3_controls/expr_per_gene.csv", "t3_he_expr_controls_per_gene.csv"), ("ceiling/per_gene_ceiling.csv", "noise_ceiling_per_gene.csv")]:
    shutil.copy(f"{B}/out/{src}", f"{O}/results/{dst}")
for f in sorted(glob.glob(f"{B}/scripts/*.py")):
    if not os.path.basename(f).startswith(("_", "00_")):
        shutil.copy(f, f"{O}/scripts/")
shutil.copy(f"{B}/release_staging/README_benchmark.md", f"{O}/README.md")

rows = []
for root, _, files in os.walk(O):
    for fn in sorted(files):
        if fn == "MANIFEST.tsv":
            continue
        fp = os.path.join(root, fn); h = hashlib.sha256()
        with open(fp, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 22), b""):
                h.update(chunk)
        rows.append((os.path.relpath(fp, O), os.path.getsize(fp), h.hexdigest()))
pd.DataFrame(rows, columns=["path", "bytes", "sha256"]).to_csv(f"{O}/MANIFEST.tsv", sep="\t", index=False)
print("files", len(rows), "| total GB", round(sum(r[1] for r in rows) / 1e9, 2))
