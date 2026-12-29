"""Inventory the v2-preview depth-tier objects for the benchmark (read-only)."""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import zarr, json, sys
P = f"{SAHA_DATA_DIR}/release_v2"
stores = [f"{P}/export/SAHA_CosMx_PROS_A2.zarr", f"{P}/export/SAHA_CosMx_PROS_A3.zarr",
          f"{P}/zarr/SAHA_XR_PROS_A2.zarr", f"{P}/zarr/SAHA_XR_PROS_A3.zarr"]
for s in stores:
    print("=" * 20, s)
    g = zarr.open_group(s, mode="r")
    for elem in g.group_keys():
        print(f"[{elem}]", list(g[elem].group_keys()) if hasattr(g[elem], "group_keys") else "")
    if "tables" in g:
        for t in g["tables"].group_keys():
            T = g["tables"][t]
            print(f"  table {t}: X shape", getattr(T.get("X"), "shape", None) if "X" in T else list(T["X"].attrs) if "X" in T else None)
            for part in ("obs", "var", "obsm", "layers", "uns"):
                if part in T:
                    keys = list(T[part].keys())
                    print(f"    {part} ({len(keys)}):", keys[:60])
            if "uns" in T:
                for k in list(T["uns"].keys())[:30]:
                    print("      uns.", k, dict(T["uns"][k].attrs) if hasattr(T["uns"][k], "attrs") else "")
