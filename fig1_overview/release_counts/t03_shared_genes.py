"""Task 3: shared genes CosMx UCC 1K x Xenium Multi-tissue 377, and CosMx 19K x Xenium 5K.
Reads var names only (h5py / zarr); never loads X. Writes the gene lists next to this script."""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import h5py, zarr, re, pandas as pd, os
B = f"{SAHA_DATA_DIR}/"
OUT = os.path.dirname(os.path.abspath(__file__))
def h5var(f):
    with h5py.File(f, "r") as h:
        g = h["var"]; k = g.attrs.get("_index", "_index")
        return [x.decode() if isinstance(x, bytes) else x for x in g[k][:]]
CTRL = re.compile(r"^(SystemControl|Negative|NegPrb|FalseCode|BLANK|Unassigned|Deprecated)", re.I)
# CosMx UCC 1K: v1 preprint per-organ objects (all 1207-var objects share the same var; 1414-var ones add 207 FalseCode)
ucc_files = [B + f"2025_SAHA/Data/preprocessed/h5ad/RNA/SAHA_{o}_RNA.h5ad" for o in ["APE","COL","ILE","LN","PANC","PROS","STO","BM"]]
ucc_sets = [set(v for v in h5var(f) if not CTRL.match(v)) for f in ucc_files]
assert all(s == ucc_sets[0] for s in ucc_sets), "UCC panels differ between organ objects"
ucc = ucc_sets[0]
# Xenium Multi-tissue 377: per-sample objects (MS01 and SJJP02 runs)
xen_files = [B + "2025_SAHA/Data/preprocessed/h5ad_sample/RNA/" + f for f in ["SAHA_XR_PANC_A1_MS01_RNA.h5ad", "SAHA_XR_APE_A9_SJJP02_01_RNA.h5ad", "SAHA_XR_ILE_A1_MS01_01_RNA.h5ad"]]
xen_sets = [set(v for v in h5var(f) if not CTRL.match(v)) for f in xen_files]
assert all(s == xen_sets[0] for s in xen_sets)
xen = xen_sets[0]
shared = sorted(ucc & xen)
print(f"CosMx UCC 1K targets: {len(ucc)}; Xenium MT 377 targets: {len(xen)}; shared (exact symbol): {len(shared)}")
print("composite CosMx names (contain '/' or ','):", sorted(v for v in ucc if "/" in v or "," in v))
def expand(n):  # 'FCGR3A/B' -> FCGR3A, FCGR3B ; 'CCL3/L1/L3' -> CCL3, CCL3L1, CCL3L3
    parts = n.split("/"); base = parts[0]; out = [base]
    for q in parts[1:]:
        out.append(base[: len(base) - len(q)] + q if len(q) < len(base) and not q.startswith("L") else re.sub(r"\d+$", "", base) + q if q.startswith("L") else q)
    return out
comp = {n: expand(n) for n in ucc if "/" in n}
comp_hits = {n: [g for g in e if g in xen] for n, e in comp.items() if any(g in xen for g in e)}
print("composite CosMx probes matching a Xenium MT gene:", comp_hits)
pd.Series(shared, name="gene").to_csv(f"{OUT}/t03_shared_UCC1K_XeniumMT377.csv", index=False)
# CosMx 19K (v2 PROS_A2 release object, tables/rna/var kind=='target') x Xenium Prime 5K (10x vendor list)
g = zarr.open(B + "release_v2/export/SAHA_CosMx_PROS_A2.zarr/tables/rna/var", mode="r")
idx = g["_index"][:]; kind = g["kind"]["categories"][:][g["kind"]["codes"][:]]
c19 = set(idx[kind == "target"])
x5k = set(pd.read_excel(B + "SAHA/10_References/Gene_Panels/Xenium-Prime-5K-Human-Pan-Tissue-and-Pathways-Panel-Gene-List.xlsx", sheet_name=1).Gene.astype(str))
s2 = sorted(c19 & x5k)
print(f"CosMx 19K targets: {len(c19)}; Xenium Prime 5K vendor list: {len(x5k)}; shared: {len(s2)}; 5K not in 19K: {len(x5k - c19)}")
pd.Series(s2, name="gene").to_csv(f"{OUT}/t03_shared_CosMx19K_Xenium5K.csv", index=False)
print("UCC1K ∩ 5K:", len(ucc & x5k), " MT377 ∩ 19K:", len(xen & c19))
