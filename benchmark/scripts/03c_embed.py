"""Step 3c: same-section H&E embeddings per cell (2026-11-20).

For every benchmark cell, crop the same-section H&E (original SVS, 0.2476 um/px) centred on the refined cell
coordinate and embed it with pathology foundation models:
  uni2_112um : UNI2-h, 224 px at ~0.5 um/px (112 um context; read 452 px at level 0, resize to 224)
  uni2_56um  : UNI2-h, 224 px at native ~0.25 um/px (56 um context)
  conch_112um: CONCH ViT-B/16 image encoder (its own preprocessing) on the 112 um crop
Also writes a per-cell on-tissue QC from the central 8 um: fraction of non-background pixels and mean
hematoxylin (colour deconvolution). Cells whose centre sits on empty glass are flagged, not dropped.
Usage: python 03c_embed.py [--test N]   (test mode embeds N random cells and prints shapes / timings)
Outputs (out/he_embed/): <model>.npy (float16, rows = cells in he_index.csv.gz order), he_index.csv.gz (with QC)
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import argparse, os, time, numpy as np, pandas as pd, torch, openslide
from torch.utils.data import Dataset, DataLoader
from PIL import Image
# hematoxylin via Ruifrok-Johnston colour deconvolution (same stain matrix as skimage.rgb2hed), numpy only
_HED = np.linalg.inv(np.array([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11], [0.27, 0.57, 0.78]]))
def hematoxylin(rgb01):
    od = -np.log(np.clip(rgb01, 1e-6, 1))
    return (od.reshape(-1, 3) @ _HED)[:, 0].reshape(rgb01.shape[:2])

HE = f"{SAHA_DATA_DIR}/release_v2/he"
O = f"{SAHA_DATA_DIR}/analysis/I_depth_benchmark/out"
ap = argparse.ArgumentParser(); ap.add_argument("--test", type=int, default=0); a = ap.parse_args()
OUT = f"{O}/he_embed" + ("_test" if a.test else ""); os.makedirs(OUT, exist_ok=True)

xy = pd.read_csv(f"{O}/he_coords_refined.csv.gz", index_col=0)[["slide", "svs_x_ref", "svs_y_ref"]]
if a.test:
    xy = xy.sample(a.test, random_state=0)
xy = xy.reset_index().rename(columns={"index": "rna_cell"}) if "rna_cell" not in xy.columns else xy.reset_index(drop=True)
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


class Crops(Dataset):
    def __init__(self, df):
        self.df = df; self.h = {}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        if r.slide not in self.h:
            self.h[r.slide] = openslide.OpenSlide(f"{HE}/PROS_{r.slide}_same_slide_H&E.svs")
        o = self.h[r.slide]
        cx, cy = int(round(r.svs_x_ref)), int(round(r.svs_y_ref))
        big = o.read_region((cx - 226, cy - 226), 0, (452, 452)).convert("RGB")      # 112 um
        small = big.crop((226 - 112, 226 - 112, 226 + 112, 226 + 112))               # 56 um, native
        c112 = big.resize((224, 224), Image.BILINEAR)
        arr = np.asarray(big, dtype=np.float32) / 255.0
        ctr = arr[226 - 16:226 + 16, 226 - 16:226 + 16]                               # central ~8 um
        tissue = float((ctr.mean(-1) < 0.85).mean())
        hema = float(hematoxylin(ctr).mean())
        norm = lambda im: torch.from_numpy(((np.asarray(im, dtype=np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)).float()
        return norm(c112), norm(small), np.asarray(c112, dtype=np.uint8), tissue, hema


def collate(b):
    return (torch.stack([x[0] for x in b]), torch.stack([x[1] for x in b]),
            [x[2] for x in b], torch.tensor([x[3] for x in b]), torch.tensor([x[4] for x in b]))


dev = "cuda"
import timm
uni = timm.create_model("hf-hub:MahmoodLab/UNI2-h", pretrained=True, img_size=224, patch_size=14, depth=24,
                        num_heads=24, init_values=1e-5, embed_dim=1536, mlp_ratio=2.66667 * 2, num_classes=0,
                        no_embed_class=True, mlp_layer=timm.layers.SwiGLUPacked, act_layer=torch.nn.SiLU,
                        reg_tokens=8, dynamic_img_size=True).to(dev).eval().half()
from conch.open_clip_custom import create_model_from_pretrained
conch, conch_pre = create_model_from_pretrained("conch_ViT-B-16", "hf_hub:MahmoodLab/conch")
conch = conch.to(dev).eval().half()

dl = DataLoader(Crops(xy), batch_size=256, num_workers=8, collate_fn=collate, persistent_workers=False)
E = {"uni2_112um": [], "uni2_56um": [], "conch_112um": []}; T, Hm = [], []
t0 = time.time()
with torch.inference_mode():
    for k, (b112, b56, raw, tis, hem) in enumerate(dl):
        E["uni2_112um"].append(uni(b112.to(dev).half()).float().cpu().numpy().astype(np.float16))
        E["uni2_56um"].append(uni(b56.to(dev).half()).float().cpu().numpy().astype(np.float16))
        cb = torch.stack([conch_pre(Image.fromarray(x)) for x in raw]).to(dev).half()
        E["conch_112um"].append(conch.encode_image(cb, proj_contrast=False, normalize=False).float().cpu().numpy().astype(np.float16))
        T.append(tis.numpy()); Hm.append(hem.numpy())
        if k % 50 == 0:
            done = (k + 1) * 256
            print(f"batch {k} | {done} cells | {done / (time.time() - t0):.0f} cells/s", flush=True)
for name, v in E.items():
    m = np.concatenate(v); np.save(f"{OUT}/{name}.npy", m); print(name, m.shape, m.dtype)
idx = xy.assign(center_tissue_frac=np.concatenate(T), center_hematoxylin=np.concatenate(Hm))
idx["on_tissue"] = idx.center_tissue_frac >= 0.25
idx.to_csv(f"{OUT}/he_index.csv.gz", index=False)
print("on_tissue fraction by slide:", idx.groupby("slide").on_tissue.mean().round(3).to_dict())
print(f"total {len(idx)} cells in {time.time() - t0:.0f} s")
