"""Cut same-section H&E for selected cores (2026-11-21), for the spatial example panels.

Usage: python 10_he_core_crops.py A3:<core_id> A2:<core_id> ...
For each core: bounding box of its cells' refined SVS coordinates (out/pred/t3_celltype.parquet) + 40 um margin,
read in level-0 tiles, each downsampled 4x (~1 um/px). Writes out/pred/he_<slide>_<core>.png and a json with the
crop origin (level-0 px) and scale, so cell SVS coordinates can be overlaid: px = (svs - x0) / 4.
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import json, sys, numpy as np, pandas as pd, openslide
from PIL import Image

B = f"{SAHA_DATA_DIR}/analysis/I_depth_benchmark"
HE = f"{SAHA_DATA_DIR}/release_v2/he"
DS, MARGIN = 4, int(40 / 0.2476)
t3 = pd.read_parquet(f"{B}/out/pred/t3_celltype.parquet", columns=["slide", "core_id", "svs_x_ref", "svs_y_ref"])
for arg in sys.argv[1:]:
    s, core = arg.split(":", 1)
    d = t3[(t3.slide == s) & (t3.core_id.astype(str) == core)]
    assert len(d), arg
    x0, y0 = int(d.svs_x_ref.min()) - MARGIN, int(d.svs_y_ref.min()) - MARGIN
    w, h = int(d.svs_x_ref.max()) + MARGIN - x0, int(d.svs_y_ref.max()) + MARGIN - y0
    sl = openslide.OpenSlide(f"{HE}/PROS_{s}_same_slide_H&E.svs")
    # ponytail: tiled level-0 reads; one large read_region crashed openslide (free(): invalid next size)
    T = 1024; im = Image.new("RGB", (w // DS, h // DS), "white")
    for ty in range(0, h, T):
        for tx in range(0, w, T):
            tw, th = min(T, w - tx), min(T, h - ty)
            t = sl.read_region((x0 + tx, y0 + ty), 0, (tw, th)).convert("RGB").resize((max(tw // DS, 1), max(th // DS, 1)))
            im.paste(t, (tx // DS, ty // DS))
    tag = f"{s}_{core}".replace("/", "-")
    im.save(f"{B}/out/pred/he_{tag}.png")
    json.dump(dict(slide=s, core=core, x0=x0, y0=y0, ds=DS, um_per_px=0.2476 * DS), open(f"{B}/out/pred/he_{tag}.json", "w"))
    print(tag, im.size, flush=True)
