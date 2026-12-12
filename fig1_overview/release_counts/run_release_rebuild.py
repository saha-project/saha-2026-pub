"""Run saha-data-access table builders with the real local paths.

The public repo carries placeholder paths (/path/to/...) for Table 1 and the
PANC config; this patches them in at runtime so no private path lands in git.

Usage (from anywhere):
    python run_release_rebuild.py donors [--dry-run]
    python run_release_rebuild.py coverage
    python run_release_rebuild.py breakdown
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import importlib, os, sys
from pathlib import Path

ROOT = Path(f"{SAHA_DATA_DIR}")
REPO = ROOT / "saha-data-access"
TABLE1 = ROOT / "nature_2026_upload/Upload/Tables/Table_1.xlsx"
CONFIG = ROOT / "SAHA/02_Code/Configs/ProjectConfigs/ProjectConfig_PANC_Combined.yaml"

os.chdir(REPO)
sys.path.insert(0, str(REPO / "scripts"))
step, rest = sys.argv[1], sys.argv[2:]
mod = {"donors": "build_donors_table", "coverage": "cohort_coverage",
       "breakdown": "release_breakdown"}[step]
m = importlib.import_module(mod)
m.TABLE1 = TABLE1
if hasattr(m, "CONFIG"):
    m.CONFIG = CONFIG
if step == "donors":
    rest = ["--qc-dir", "zenodo/donor_qc"] + rest
sys.argv = [mod + ".py"] + rest
m.main()
