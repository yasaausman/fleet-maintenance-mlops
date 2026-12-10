"""Ingestion: find a month's raw files, read them with retries, and log every failure."""
import logging
import time
from pathlib import Path

import pandas as pd

from fleet.config import RAW

log = logging.getLogger("fleet.ingest")


class IngestError(RuntimeError):
    """A file could not be read after all retries."""


def read_csv_with_retry(path, retries=3, delay=1.0, reader=pd.read_csv):
    """Read a CSV as text (types are parsed later, in cleaning).

    A missing file fails at once (retrying will not create it). Any other read error
    (locked file, partial download, network drive hiccup) is retried with a growing wait.
    Every failure is logged; nothing is swallowed.
    """
    path = Path(path)
    if not path.exists():
        log.error("missing file: %s", path)
        raise FileNotFoundError(path)
    last = None
    for attempt in range(1, retries + 1):
        try:
            df = reader(path, dtype=str)
            log.info("read %s rows=%d cols=%d attempt=%d", path.name, len(df), df.shape[1], attempt)
            return df
        except Exception as e:  # noqa: BLE001 - we log and re-raise below
            last = e
            log.warning("read failed %s attempt %d/%d: %s", path.name, attempt, retries, e)
            if attempt < retries:
                time.sleep(delay * attempt)
    log.error("giving up on %s after %d attempts", path.name, retries)
    raise IngestError(f"could not read {path}") from last


def find_file(kind: str, month: str, raw_dir: Path = RAW) -> Path:
    """kind is 'telemetry' or 'repairs'; history and batches live in different folders."""
    for sub in ("history", "batches"):
        p = raw_dir / sub / f"{kind}_{month}.csv"
        if p.exists():
            return p
    return raw_dir / "batches" / f"{kind}_{month}.csv"  # read_csv_with_retry logs and raises


def load_month(month: str, raw_dir: Path = RAW):
    tele = read_csv_with_retry(find_file("telemetry", month, raw_dir))
    reps = read_csv_with_retry(find_file("repairs", month, raw_dir))
    return tele, reps


def load_vehicles(raw_dir: Path = RAW) -> pd.DataFrame:
    return read_csv_with_retry(raw_dir / "history" / "vehicles.csv")
