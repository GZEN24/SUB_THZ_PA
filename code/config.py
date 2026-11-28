"""Paths used by every script in this repository.

DATA_ROOT   third-party measurement data (not redistributed; see data/README.md). Override: PA_DATA_ROOT
REF         stored results used in the paper (read-only reference, tracked in git)
RESULTS     where re-runs write their output (default results_rerun/, git-ignored). Override: PA_RESULTS_DIR
REVISION    working directory of the revision-round scripts inside RESULTS; pre-filled with the stored
            intermediate files so that downstream scripts (build_tables, figures) can run on their own.
"""
import os
import shutil
from pathlib import Path

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent
DATA_ROOT = Path(os.environ.get("PA_DATA_ROOT", ROOT / "data" / "raw"))
DARUS_5816 = DATA_ROOT / "doi-10.18419-darus-5816"   # waveform records, conditions A-D
DARUS_5127 = DATA_ROOT / "doi-10.18419-darus-5127"   # CW AM/AM-AM/PM sweeps
REF = ROOT / "results"
RESULTS = Path(os.environ.get("PA_RESULTS_DIR", ROOT / "results_rerun"))
REVISION = RESULTS / "revision"
for _d in (RESULTS, REVISION, REVISION / "Figures"):
    _d.mkdir(parents=True, exist_ok=True)
for _f in list((REF / "revision").glob("*.json")) + list((REF / "revision").glob("*.npz")):
    if not (REVISION / _f.name).exists():
        shutil.copy2(_f, REVISION / _f.name)
