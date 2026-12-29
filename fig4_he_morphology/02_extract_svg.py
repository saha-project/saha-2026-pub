"""Extract from the Fig 2 SVG: (1) the text terms, (2) the panel-e 'CCA Correlation' heatmap values,
read from the vector cell fills and mapped onto the embedded colorbar (-2..2)."""
import re, html, base64, io, sys, json
from collections import Counter
import numpy as np, pandas as pd
from PIL import Image
SVG = sys.argv[1]; OUT = sys.argv[2]
s = open(SVG, encoding="utf8").read()
txt = [html.unescape(re.sub("<[^>]+>", "", m)).strip() for m in re.findall(r"<text[^>]*>(.*?)</text>", s, re.S)]
TERMS = ["colonic crypt","extracellular matrix","lymphoid follicle","neutrophils","T cells","lymphoid aggregate","villi",
 "B cells","lymphocytes","immune cells","paneth cells","fibroblasts","epithelial cells","basal cells","lamina propria",
 "mucosa","submucosa","goblet cell","intestinal glands","Brunner's glands","seromucous glands","dendritic cells",
 "endothelium","muscle","muscularis","pericytes","adipose tissue","capillary","mesothelium","glandular",
 "connective tissue","serosa"]
assert all(t in txt for t in TERMS)
pd.DataFrame({"term": TERMS, "n_labels_in_svg": [txt.count(t) for t in TERMS]}).to_csv(f"{OUT}/fig2_svg_terms.csv", index=False)

i = s.find("CCA Correlation")
cb = [m for m in re.finditer(r'<image[^>]*?base64,\s*([A-Za-z0-9+/=\s]+)"', s) if 7990000 < m.start() < 7992000][0]
bar = np.asarray(Image.open(io.BytesIO(base64.b64decode(re.sub(r"\s", "", cb.group(1))))).convert("RGB"))[:, bar_x := 37].astype(float) if False else \
      np.asarray(Image.open(io.BytesIO(base64.b64decode(re.sub(r"\s", "", cb.group(1))))).convert("RGB"))[:, 37].astype(float)
vals = np.linspace(-1, 1, len(bar))      # panel-e colorbar reads -1..1 in the PNG; stored image top = blue
cells = []
for m in re.finditer(r"<path(.*?)/>", s[7600000:i], re.S):
    e = m.group(1)
    f = re.search(r"fill:(#[0-9a-fA-F]{6})", e)
    d = re.search(r'\bd="([^"]+)"', e)
    if not f or not d or f.group(1) in ("#110f0d", "#ffffff"): continue
    nums = [float(v) for v in re.findall(r"-?\d+\.?\d*", d.group(1))]
    tr = re.search(r"matrix\(([^)]+)\)", e)
    x, y = nums[0], nums[1]
    if tr:
        a, b, c, dd, ex, fy = [float(v) for v in tr.group(1).split(",")]
        x, y = a * x + c * y + ex, b * x + dd * y + fy
    cells.append((x, y, f.group(1)))
df = pd.DataFrame(cells, columns=["x", "y", "fill"])
# heatmap = the largest group sharing a regular grid
xs, ys = np.round(df.x, 0), np.round(df.y, 0)
cx = Counter(xs); cy = Counter(ys)
gx = sorted(v for v, n in cx.items() if n >= 10); gy = sorted(v for v, n in cy.items() if n >= 8)
df = df[np.isin(xs, gx) & np.isin(ys, gy)].copy()
print("grid", len(gx), "x", len(gy), "cells", len(df))
rgb = np.array([[int(h[k:k+2], 16) for k in (1, 3, 5)] for h in df.fill], float)
df["value"] = vals[np.argmin(((rgb[:, None, :] - bar[None]) ** 2).sum(-1), 1)]
df["col"] = np.searchsorted(gx, np.round(df.x, 0)); df["row"] = np.searchsorted(gy, np.round(df.y, 0))
df = df[df.x < 560]         # panel e only (panel f is the 18 x 32 grid to the right)
COLS = [17, 2, 11, 6, 5, 13, 0, 8, 3, 1, 14, 9, 7, 16, 4, 15, 12, 10]   # rotated tick labels, left -> right
ROWS = ["Stem", "Endothelial", "Myeloid", "Lymphoid-B", "Lymphoid-T", "Lymphoid-DC", "Lymphoid-Other",
        "Mesenchymal-Stromal", "Neuronal-Glial", "Erythroid", "Epithelial", "Lymphoid-Plasma"]
ux, uy = sorted(df.x.round().unique()), sorted(df.y.round().unique())
assert len(ux) == 18 and len(uy) == 12 and len(df) == 216, (len(ux), len(uy), len(df))
df["cluster"] = [COLS[ux.index(v)] for v in df.x.round()]
df["lineage"] = [ROWS[uy.index(v)] for v in df.y.round()]
M = df.pivot(index="lineage", columns="cluster", values="value").loc[ROWS, COLS]
M.round(3).to_csv(f"{OUT}/fig2e_published_heatmap_values.csv")
print(M.round(2).to_string())
