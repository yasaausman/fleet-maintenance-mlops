"""Paths and shared settings. Everything is relative to the repo root unless overridden by env vars."""
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("FLEET_DATA_DIR", ROOT / "data"))
RAW = DATA / "raw"            # untouched copies of the course files
CLEAN = DATA / "clean"        # cleaned monthly parquet files (tracked by DVC)
PROCESSED = DATA / "processed"  # feature + label tables
REPORTS = ROOT / "reports"    # small JSON/Markdown evidence files (committed)
LOGS = ROOT / "logs"

MLFLOW_URI = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}")
EXPERIMENT = "fleet-maintenance"
MODEL_NAME = "fleet-unplanned-repair-14d"

HISTORY_MONTHS = [f"2025-{m:02d}" for m in range(1, 7)]
BATCH_MONTHS = [f"2025-{m:02d}" for m in range(7, 13)]
HORIZON_DAYS = 14


def load_rules() -> dict:
    with open(ROOT / "rules.yaml") as f:
        return yaml.safe_load(f)
