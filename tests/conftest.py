import numpy as np
import pandas as pd
import pytest

from fleet.clean import TELEMETRY_COLUMNS
from fleet.config import RAW
from fleet.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES

HAS_DATA = (RAW / "history" / "vehicles.csv").exists()
needs_data = pytest.mark.skipif(not HAS_DATA, reason="course data not downloaded (scripts/get_data.py)")


def raw_telemetry(n_vehicles=3, days=5, start="2025-03-01", seed=0) -> pd.DataFrame:
    """A small, healthy raw telemetry frame (all text, like the CSV)."""
    rng = np.random.default_rng(seed)
    rows = []
    for v in range(1, n_vehicles + 1):
        odo = 100_000.0 + 1000 * v
        for d in pd.date_range(start, periods=days):
            odo += 90
            rows.append({
                "date": d.strftime("%Y-%m-%d"), "vehicle_id": f"V{v:03d}", "driver_id": f"D{v:03d}",
                "driver_name": "Test Person", "odometer_km": odo, "km_today": 90.0,
                "engine_hours_today": 3.0, "idle_min": 37.0, "avg_speed_kmh": 37.0,
                "harsh_brake_count": 2, "harsh_accel_count": 1,
                "max_engine_temp_c": round(95 + rng.normal(), 1), "min_oil_pressure_kpa": 255.0,
                "min_battery_v": 12.3, "min_tire_pressure_kpa": 228.0, "fuel_l_per_100km": 13.0,
                "active_fault_codes": 0, "cargo_load_pct": 40.0, "ambient_temp_c": 10.0,
                "last_service_date": "2025-01-15", "last_service_odometer_km": 95_000.0,
            })
    return pd.DataFrame(rows)[TELEMETRY_COLUMNS].astype(str)


def vehicles_frame(n=3) -> pd.DataFrame:
    return pd.DataFrame({"vehicle_id": [f"V{v:03d}" for v in range(1, n + 1)],
                         "vehicle_type": "van", "make": "ford", "model_year": 2018,
                         "depot": "east", "fuel_type": "diesel"})


def repairs_frame(rows) -> pd.DataFrame:
    """rows: list of (vehicle_id, 'YYYY-MM-DD', planned)"""
    return pd.DataFrame([{"repair_id": f"R{i}", "vehicle_id": v, "repair_date": pd.Timestamp(d),
                          "repair_type": "brakes", "planned": p, "cost_usd": 100.0, "downtime_days": 1}
                         for i, (v, d, p) in enumerate(rows)])


def synthetic_features(n=3000, seed=0) -> pd.DataFrame:
    """Feature table with a known signal: more fault codes and longer since service -> more repairs."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.normal(size=n) for c in NUMERIC_FEATURES})
    df["active_fault_codes_7d"] = rng.poisson(0.3, n).astype(float)
    df["days_since_service"] = rng.uniform(0, 200, n)
    for c in CATEGORICAL_FEATURES:
        df[c] = rng.choice(["a", "b", "c"], n)
    logit = -2.5 + 1.5 * df["active_fault_codes_7d"] + 0.01 * df["days_since_service"]
    df["label"] = (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(int)
    df["vehicle_id"] = [f"V{i % 50 + 1:03d}" for i in range(n)]
    df["date"] = pd.Timestamp("2025-03-01")
    return df
