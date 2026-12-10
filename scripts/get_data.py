"""Fetch the course data into data/raw/ (the data is not committed to this repo).

Default: download from the public course repo on GitHub.
  python scripts/get_data.py                    # history + every batch posted so far
  python scripts/get_data.py --until 2025-09    # stop at a month
  python scripts/get_data.py --from-local ../mlops-course-material   # copy from a local clone
Files are copied byte for byte; the originals are never edited.
"""
import argparse
import shutil
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
BASE = "https://raw.githubusercontent.com/MLOps-class/mlops-course-material/main/project/data"
HISTORY = ["vehicles.csv"] + [f"{k}_2025-{m:02d}.csv" for m in range(1, 7) for k in ("telemetry", "repairs")]
BATCH_MONTHS = [f"2025-{m:02d}" for m in range(7, 13)]


def download(url: str, dest: Path, retries: int = 3) -> bool:
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(url, timeout=30)
            if r.status_code == 404:
                return False
            r.raise_for_status()
            dest.write_bytes(r.content)
            return True
        except requests.RequestException as e:
            print(f"  attempt {attempt}/{retries} failed for {url}: {e}", file=sys.stderr)
            time.sleep(2 * attempt)
    raise SystemExit(f"could not download {url}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--until", default="2025-12", help="last batch month to fetch (YYYY-MM)")
    ap.add_argument("--from-local", type=Path, help="path to a local clone of the course repo")
    a = ap.parse_args()
    wanted = [("history", f) for f in HISTORY] + [
        ("batches", f"{k}_{m}.csv") for m in BATCH_MONTHS if m <= a.until for k in ("telemetry", "repairs")]
    for sub, name in wanted:
        dest = RAW / sub / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if a.from_local:
            src = a.from_local / "project" / "data" / sub / name
            if src.exists():
                shutil.copyfile(src, dest)
                print(f"copied {sub}/{name}")
            else:
                print(f"not posted yet: {sub}/{name}")
        elif download(f"{BASE}/{sub}/{name}", dest):
            print(f"downloaded {sub}/{name}")
        else:
            print(f"not posted yet: {sub}/{name}")


if __name__ == "__main__":
    main()
