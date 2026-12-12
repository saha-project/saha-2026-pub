"""Task 2: unique donor (patient) count in v1 release.
Sources: data/donors.parquet (donor_patient) + SAHA_sampleinfo.xlsx PatientInfo (demographics, for PANC_A1 pairing).
Prints counts only (no identifiers)."""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import pandas as pd
R = f"{SAHA_DATA_DIR}/SAHA/"
d = pd.read_parquet(R + "08_Consortium/DataSharing/saha-data-access/data/donors.parquet")
d = d[d.in_release].copy()
# Strict: patient = donor_patient if given, else the core itself (tracker convention: each row = one patient)
d["patient_strict"] = d.donor_patient.fillna(d.donor_core)
# Deduced: PANC_A1 cores share identical age/sex/comorbidity/source in consecutive pairs -> group by demographics
p = pd.read_excel(R + "09_Documentation/trackers/SAHA_sampleinfo.xlsx", "PatientInfo")
pa = p[p.Sample.astype(str).str.startswith("PANC_A1_")]
key = pa[["Age", "Sex", "Tissue source", "Comorbidity"]].astype(str).agg("|".join, axis=1)
panc_map = dict(zip(pa.Sample, "PANC_A1_pt" + key.factorize()[0].astype(str)))
d["patient_deduced"] = d.patient_strict.map(lambda x: panc_map.get(x, x))
d["cond2"] = d.condition.map({"normal": "healthy"}).fillna(d.condition)
print("cores in release:", len(d))
for col in ["patient_strict", "patient_deduced"]:
    print(f"\n== {col}: unique donors across release = {d[col].nunique()}")
    t = d.groupby(["organ", "cond2"])[col].nunique().unstack(fill_value=0)
    t["cores"] = d.groupby("organ").size()
    print(t.to_string())
    print("by condition (unique across organs):", d.groupby("cond2")[col].nunique().to_dict())
# patients spanning >1 organ (Dulai ileum+rectum)
multi = d.groupby("patient_strict").organ.nunique()
print("\npatients with cores in >1 organ:", (multi > 1).sum())
dul = d[d.donor_core.str.match(r"^I0\d{3}_")]
print("Dulai blocks:", len(dul), "patients:", dul.donor_patient.nunique(), dul.groupby("organ").donor_patient.nunique().to_dict())
# PANC_A1 pairing check
print("PANC_A1 rows:", len(pa), "distinct demographic keys:", key.nunique())
