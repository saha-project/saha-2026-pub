SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import json, glob, numpy as np, sys
R = f"{SAHA_DATA_DIR}/release_v1/"
pairs = {"SAHA_HE_APE_A9_SJ01":("saha-v1-appendix/SAHA_CR_APE_A9_SJ01","he_serial_section"),
 "SAHA_HE_APE_A9_TAP03":("saha-v1-appendix/SAHA_CR_APE_A9_TAP03","he_serial_section"),
 "SAHA_HE_ILE_A1_SJ01":("saha-v1-ileum/SAHA_CR_ILE_A1_SJ01","he_serial_section"),
 "SAHA_HE_ILE_A1_TAP03":("saha-v1-ileum/SAHA_CR_ILE_A1_TAP03","he_serial_section"),
 "SAHA_HE_COL_A1_EC02":("saha-v1-colon/SAHA_CR_COL_A1_EC02","he_serial_section"),
 "SAHA_HECR_COL_A1_EC02":("saha-v1-colon/SAHA_CR_COL_A1_EC02","he_same_section"),
 "SAHA_HE_COL_A1_SJ01":("saha-v1-colon/SAHA_CR_COL_A1_SJ01","he_serial_section"),
 "SAHA_HE_COL_A1_TAP01":("saha-v1-colon/SAHA_CR_COL_A1_TAP01","he_serial_section")}
regs = glob.glob(f"{SAHA_DATA_DIR}/release_qc/he_v1/**/*.he_registration.json", recursive=True)
out = {}
for slide,(st,el) in pairs.items():
    a = json.load(open(R+st+".zarr/images/"+el+"/zarr.json"))["attributes"]["ome"]["multiscales"][0]["coordinateTransformations"][0]["affine"]
    # rows: c ; x_out ; y_out with input (c,y,x) -> convert to xy 3x3
    A = np.array([[a[1][2], a[1][1], a[1][3]],[a[2][2], a[2][1], a[2][3]],[0,0,1]])
    samp = st.split("/")[1]
    best = []
    for r in regs:
        if samp+"." not in r.split("/")[-1]: continue
        try: d = json.load(open(r))
        except Exception: continue
        if "affine_he_fullres_px_to_global_px" not in d: continue
        F = np.array(d["affine_he_fullres_px_to_global_px"])
        T = np.linalg.inv(F) @ A
        err = np.abs(T[:2,:2]-np.eye(2)).max()
        best.append((err, r, T[0,2], T[1,2], d.get("he_file"), d.get("he_mpp")))
    best.sort(key=lambda b: b[0])
    print("==", slide, el, "A_lin det^.5=", np.sqrt(abs(np.linalg.det(A[:2,:2]))))
    for b in best[:3]: print("   ", "%.2e"%b[0], b[1].split("/")[-1], "t=(%.3f, %.3f)"%(b[2],b[3]), b[4], b[5])
    if best and best[0][0] < 1e-6:
        out[slide] = dict(store=st, element=el, reg=best[0][1], he_file=best[0][4], crop_t=[best[0][2],best[0][3]],
                          A_full=np.linalg.inv(np.array([[1,0,best[0][2]],[0,1,best[0][3]],[0,0,1]])).tolist())
        out[slide]["A_full"] = (A @ np.linalg.inv(np.array([[1,0,best[0][2]],[0,1,best[0][3]],[0,0,1]]))).tolist()
json.dump(out, open(f"{SAHA_DATA_DIR}/analysis/G_conch/slide_affines.json","w"), indent=1)
