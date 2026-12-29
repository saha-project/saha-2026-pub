SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
# Tally cell-type label columns across v1 release zarrs (read-only; obs only).
import zarr, glob, os, pandas as pd, anndata as ad
read_elem = getattr(getattr(ad, "io", None), "read_elem", None) or ad.experimental.read_elem
R=f"{SAHA_DATA_DIR}/release_v1"; rows=[]
for z in sorted(glob.glob(R+"/*/*.zarr")):
    rec=z.split("/")[-2]; sid=os.path.basename(z)[:-5]
    for t in sorted(os.listdir(z+"/tables")) if os.path.isdir(z+"/tables") else []:
        if not os.path.isdir(f"{z}/tables/{t}/obs"): continue
        obs=read_elem(zarr.open(f"{z}/tables/{t}/obs",mode="r"))
        org=str(obs["organ"].iloc[0]) if "organ" in obs else ""
        for c in obs.columns:
            if ("cell_type" in c.lower() or "celltype" in c.lower()) and not c.endswith(("_source","_confidence")):
                for lab,n in obs[c].astype(str).value_counts().items():
                    rows.append(dict(record=rec,sample_id=sid,table=t,column=c,label=lab,n=int(n)))
pd.DataFrame(rows).to_csv("ct_counts.csv",index=False); print("done",len(rows))
