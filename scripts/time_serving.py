"""Timing comparison: batch scoring in-process vs the API (one call per row, and one batch call).
Starts the API on a free local port with a throwaway API key, then writes reports/serving_timing.json.

  python scripts/time_serving.py --rows 500
"""
import argparse
import json
import os
import secrets
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fleet.features import FEATURES  # noqa: E402
from fleet.serve import load_model  # noqa: E402


def rows_for_api(df: pd.DataFrame) -> list[dict]:
    out = df[["vehicle_id", "date"] + FEATURES].copy()
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    return [{k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in r.items()}
            for r in out.to_dict(orient="records")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=500)
    a = ap.parse_args()
    latest = sorted((ROOT / "data" / "processed").glob("dataset_upto_*.parquet"))[-1]
    df = pd.read_parquet(latest).sample(a.rows, random_state=0)
    payload = rows_for_api(df)

    model = load_model()
    batch_runs = []
    for _ in range(5):
        t = time.perf_counter()
        model.predict_proba(df[FEATURES])
        batch_runs.append(time.perf_counter() - t)

    key = secrets.token_hex(16)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = {**os.environ, "API_KEY": key}
    server = subprocess.Popen([sys.executable, "-m", "uvicorn", "fleet.serve:app", "--port", str(port),
                               "--log-level", "warning"], cwd=ROOT, env=env)
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(60):
            try:
                if requests.get(f"{url}/health", timeout=1).ok:
                    break
            except requests.ConnectionError:
                time.sleep(0.5)
        else:
            raise SystemExit("API did not start")
        h = {"x-api-key": key}
        sess = requests.Session()
        single = []
        t0 = time.perf_counter()
        for row in payload:
            t = time.perf_counter()
            r = sess.post(f"{url}/predict", json=row, headers=h, timeout=10)
            r.raise_for_status()
            single.append(time.perf_counter() - t)
        single_total = time.perf_counter() - t0
        batch_api = []
        for _ in range(5):
            t = time.perf_counter()
            r = sess.post(f"{url}/predict_batch", json={"rows": payload}, headers=h, timeout=60)
            r.raise_for_status()
            batch_api.append(time.perf_counter() - t)
    finally:
        server.terminate()
        server.wait(timeout=10)

    ms = lambda s: round(s * 1000, 2)  # noqa: E731
    result = {
        "rows": a.rows, "data": latest.name,
        "in_process_batch_ms_median": ms(statistics.median(batch_runs)),
        "api_one_call_per_row_total_ms": ms(single_total),
        "api_one_call_per_row_median_ms": ms(statistics.median(single)),
        "api_one_call_per_row_p95_ms": ms(float(np.percentile(single, 95))),
        "api_batch_call_ms_median": ms(statistics.median(batch_api)),
    }
    result["rows_per_second"] = {
        "in_process_batch": round(a.rows / statistics.median(batch_runs)),
        "api_per_row": round(a.rows / single_total),
        "api_batch": round(a.rows / statistics.median(batch_api))}
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "serving_timing.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
