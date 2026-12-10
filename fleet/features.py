"""Point-in-time features and the 14-day label.

Rule: a feature for (vehicle, date) uses only that vehicle's readings up to and including that
date, and only repairs dated strictly before it. Repairs after the date are the answer.
"""
import numpy as np
import pandas as pd

from fleet.config import HORIZON_DAYS

KEY = ["vehicle_id", "date"]
DAILY = ["odometer_km", "km_today", "engine_hours_today", "idle_min", "avg_speed_kmh",
         "harsh_brake_count", "harsh_accel_count", "max_engine_temp_c", "min_oil_pressure_kpa",
         "min_battery_v", "min_tire_pressure_kpa", "fuel_l_per_100km", "active_fault_codes",
         "cargo_load_pct", "ambient_temp_c"]
ROLL = ["max_engine_temp_c", "min_oil_pressure_kpa", "min_battery_v", "min_tire_pressure_kpa",
        "active_fault_codes", "harsh_brake_count", "km_today"]
ROLL_FEATURES = [f"{c}_7d" for c in ROLL]
DERIVED = ["days_since_service", "km_since_service", "vehicle_age_years",
           "days_since_unplanned", "unplanned_prior_90d"]
NUMERIC_FEATURES = DAILY + ROLL_FEATURES + DERIVED
CATEGORICAL_FEATURES = ["vehicle_type", "make", "depot", "fuel_type"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
# Never features: driver_name (personal data, dropped in cleaning), driver_id (would let the
# model judge drivers), and anything from repairs dated on or after the row's date.


def _prior_repairs(keys: pd.DataFrame, repairs: pd.DataFrame) -> pd.DataFrame:
    """Days since the last unplanned repair and count in the 90 days before, both strictly before
    the row's date."""
    unpl = repairs.loc[repairs["planned"] == "N", ["vehicle_id", "repair_date"]]
    by_vehicle = {v: np.sort(g["repair_date"].values) for v, g in unpl.groupby("vehicle_id")}
    since = np.full(len(keys), np.nan)
    n90 = np.zeros(len(keys))
    for v, idx in keys.groupby("vehicle_id").indices.items():
        dates = by_vehicle.get(v)
        if dates is None:
            continue
        d = keys["date"].values[idx]
        before = np.searchsorted(dates, d, side="left")            # repairs < d
        start = np.searchsorted(dates, d - np.timedelta64(90, "D"), side="left")
        n90[idx] = before - start
        has = before > 0
        last = dates[np.clip(before - 1, 0, None)]
        since[idx] = np.where(has, (d - last) / np.timedelta64(1, "D"), np.nan)
    return pd.DataFrame({"days_since_unplanned": since, "unplanned_prior_90d": n90},
                        index=keys.index)


def build_features(tele: pd.DataFrame, vehicles: pd.DataFrame, repairs: pd.DataFrame) -> pd.DataFrame:
    t = tele.sort_values(KEY).reset_index(drop=True)
    out = t[KEY + DAILY].copy()
    out["days_since_service"] = (t["date"] - t["last_service_date"]).dt.days
    out["km_since_service"] = t["odometer_km"] - t["last_service_odometer_km"]
    # 7-day rolling means per vehicle, over rows dated in (date-7d, date]: past and today only.
    roll = (t.set_index("date").groupby("vehicle_id")[ROLL]
            .rolling("7D", min_periods=1).mean().reset_index(drop=True))
    out[ROLL_FEATURES] = roll.values
    out = out.merge(vehicles[["vehicle_id", "model_year"] + CATEGORICAL_FEATURES],
                    on="vehicle_id", how="left")
    out["vehicle_age_years"] = out["date"].dt.year - out.pop("model_year")
    out = out.join(_prior_repairs(out[KEY], repairs))
    out[NUMERIC_FEATURES] = out[NUMERIC_FEATURES].astype("float64")  # missing values stay legal
    return out[KEY + FEATURES]


def make_labels(keys: pd.DataFrame, repairs: pd.DataFrame, horizon: int = HORIZON_DAYS) -> pd.Series:
    """1 if the vehicle has an unplanned repair dated 1..horizon days after the row's date."""
    unpl = repairs.loc[repairs["planned"] == "N", ["vehicle_id", "repair_date"]]
    m = keys[KEY].reset_index().merge(unpl, on="vehicle_id", how="left")
    m["hit"] = (m["repair_date"] > m["date"]) & (m["repair_date"] <= m["date"] + pd.Timedelta(days=horizon))
    return m.groupby("index")["hit"].any().reindex(keys.index).astype(int)


def label_cutoff(last_data_day: pd.Timestamp, horizon: int = HORIZON_DAYS) -> pd.Timestamp:
    """Rows after this date have not had `horizon` days of repairs yet, so they are unlabeled."""
    return pd.Timestamp(last_data_day) - pd.Timedelta(days=horizon)
