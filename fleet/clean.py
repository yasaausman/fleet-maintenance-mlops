"""Cleaning rules. Each rule is counted in a report so the README can say what was changed.

The original files are never edited: cleaning reads the raw text and writes a new parquet file.
"""
import logging
import re

import numpy as np
import pandas as pd

log = logging.getLogger("fleet.clean")

TELEMETRY_COLUMNS = [
    "date", "vehicle_id", "driver_id", "driver_name", "odometer_km", "km_today",
    "engine_hours_today", "idle_min", "avg_speed_kmh", "harsh_brake_count", "harsh_accel_count",
    "max_engine_temp_c", "min_oil_pressure_kpa", "min_battery_v", "min_tire_pressure_kpa",
    "fuel_l_per_100km", "active_fault_codes", "cargo_load_pct", "ambient_temp_c",
    "last_service_date", "last_service_odometer_km",
]
REPAIR_COLUMNS = ["repair_id", "vehicle_id", "repair_date", "repair_type", "planned", "cost_usd",
                  "downtime_days"]
NUMERIC = [c for c in TELEMETRY_COLUMNS
           if c not in ("date", "vehicle_id", "driver_id", "driver_name", "last_service_date")]

# Known renames seen in the feed: new name -> our name. Extend when a batch brings a new one.
COLUMN_ALIASES: dict[str, str] = {}

# Columns that arrive in another unit: incoming name -> (our name, converter). The October batch
# sends engine temperature in Fahrenheit as max_engine_temp_f (its -999/255 codes were converted
# too; rounding to 0.1 brings them back to exactly -999/255, so the sentinel rule still works).
UNIT_CONVERSIONS = {
    "max_engine_temp_f": ("max_engine_temp_c", lambda f: ((f - 32) * 5 / 9).round(1)),
}

# Values the sensors write when they have no reading: -999 in any sensor column, and 255 (the
# 8-bit maximum) in engine temperature only. 255 kPa is a normal oil pressure, so it must stay.
SENTINELS = {"max_engine_temp_c": [-999.0, 255.0], "min_oil_pressure_kpa": [-999.0],
             "min_battery_v": [-999.0], "min_tire_pressure_kpa": [-999.0],
             "fuel_l_per_100km": [-999.0]}
SENTINEL_COLUMNS = list(SENTINELS)

# Physically possible ranges. A value outside is set to missing (the row is kept).
BOUNDS = {
    "odometer_km": (0, 2_000_000), "km_today": (0, 1_000), "engine_hours_today": (0, 24),
    "idle_min": (0, 1_440), "avg_speed_kmh": (0, 130), "harsh_brake_count": (0, 100),
    "harsh_accel_count": (0, 100), "max_engine_temp_c": (40, 150),
    "min_oil_pressure_kpa": (50, 600), "min_battery_v": (9, 16),
    "min_tire_pressure_kpa": (100, 400), "fuel_l_per_100km": (2, 60),
    "active_fault_codes": (0, 20), "cargo_load_pct": (0, 100), "ambient_temp_c": (-40, 55),
    "last_service_odometer_km": (0, 2_000_000),
}

DATE_FORMATS = ["%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y", "%Y/%m/%d"]
_ID = re.compile(r"^\s*[Vv]\s*[-_ ]?\s*0*(\d{1,4})\s*$")


def normalize_columns(df: pd.DataFrame, report: dict | None = None) -> pd.DataFrame:
    df = df.copy()
    df.columns = [re.sub(r"\s+", "_", c.strip().lower()) for c in df.columns]
    df = df.rename(columns={k: v for k, v in COLUMN_ALIASES.items() if k in df.columns})
    for src, (dst, convert) in UNIT_CONVERSIONS.items():
        if src in df and dst not in df:
            df[dst] = convert(pd.to_numeric(df.pop(src), errors="coerce")).astype("string")
            if report is not None:
                report.setdefault("unit_conversions", []).append(f"{src} -> {dst}")
    return df


def normalize_vehicle_id(s: pd.Series) -> pd.Series:
    """'V-037', 'v37', ' V037 ' -> 'V037'. Anything else -> NaN."""
    num = s.astype("string").str.extract(_ID, expand=False)
    return ("V" + num.astype("Int64").astype("string").str.zfill(3)).where(num.notna())


def parse_dates(s: pd.Series) -> pd.Series:
    """Try each known format in turn; a value that matches none becomes NaT."""
    s = s.astype("string").str.strip()
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    for fmt in DATE_FORMATS:
        todo = out.isna() & s.notna()
        if not todo.any():
            break
        out[todo] = pd.to_datetime(s[todo], format=fmt, errors="coerce")
    return out


def raw_medians(df: pd.DataFrame) -> dict:
    """Medians of the numeric columns before range checks, ignoring sentinels.
    Validation compares them with expected bands to catch unit changes (e.g. miles, Fahrenheit)."""
    out = {}
    for c in NUMERIC:
        if c in df:
            v = pd.to_numeric(df[c], errors="coerce")
            v = v[~v.isin(SENTINELS.get(c, []))]
            out[c] = None if v.dropna().empty else float(v.median())
    return out


def clean_telemetry(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    rep: dict = {"rows_in": int(len(raw))}
    df = normalize_columns(raw, rep)
    rep["missing_columns"] = [c for c in TELEMETRY_COLUMNS if c not in df]
    rep["extra_columns"] = [c for c in df.columns if c not in TELEMETRY_COLUMNS]
    if rep["extra_columns"]:
        log.warning("dropping unexpected columns: %s", rep["extra_columns"])
    df = df[[c for c in TELEMETRY_COLUMNS if c in df]].copy()
    rep["raw_medians"] = raw_medians(df)

    # Personal data: driver names never leave this function.
    df = df.drop(columns=["driver_name"], errors="ignore")

    vid = normalize_vehicle_id(df["vehicle_id"])
    rep["vehicle_id_rewritten"] = int((vid != df["vehicle_id"].str.strip()).sum() - vid.isna().sum())
    rep["vehicle_id_unparseable_dropped"] = int(vid.isna().sum())
    df["vehicle_id"] = vid
    df["date"] = parse_dates(df["date"])
    rep["date_unparseable_dropped"] = int(df["date"].isna().sum())
    df = df.dropna(subset=["vehicle_id", "date"])
    df["last_service_date"] = parse_dates(df["last_service_date"])

    for c in NUMERIC:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    sent = 0
    for c, codes in SENTINELS.items():
        if c in df:
            m = df[c].isin(codes)
            sent += int(m.sum())
            df.loc[m, c] = np.nan
    rep["sentinels_to_missing"] = sent
    oob = {}
    for c, (lo, hi) in BOUNDS.items():
        if c in df:
            m = df[c].notna() & ~df[c].between(lo, hi)
            if m.any():
                oob[c] = int(m.sum())
                df.loc[m, c] = np.nan
    # The odometer can never read less than it did at the last service.
    glitch = df["odometer_km"] < df["last_service_odometer_km"]
    if glitch.any():
        oob["odometer_below_last_service"] = int(glitch.sum())
        df.loc[glitch, "odometer_km"] = np.nan
    rep["out_of_range_to_missing"] = oob

    n = len(df)
    df = df.drop_duplicates()
    rep["exact_duplicates_dropped"] = n - len(df)
    n = len(df)
    df = df.drop_duplicates(subset=["vehicle_id", "date"], keep="first")
    rep["key_conflicts_dropped"] = n - len(df)

    df = df.sort_values(["vehicle_id", "date"]).reset_index(drop=True)
    rep["rows_out"] = int(len(df))
    rep["missing_share"] = {c: round(float(df[c].isna().mean()), 4) for c in NUMERIC if c in df}
    return df, rep


def clean_repairs(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    rep: dict = {"rows_in": int(len(raw))}
    df = normalize_columns(raw)
    rep["missing_columns"] = [c for c in REPAIR_COLUMNS if c not in df]
    df = df[[c for c in REPAIR_COLUMNS if c in df]].copy()
    df["vehicle_id"] = normalize_vehicle_id(df["vehicle_id"])
    df["repair_date"] = parse_dates(df["repair_date"])
    df["repair_type"] = df["repair_type"].astype("string").str.strip().str.lower()
    df["planned"] = df["planned"].astype("string").str.strip().str.upper()
    df["planned"] = df["planned"].replace({"YES": "Y", "NO": "N", "TRUE": "Y", "FALSE": "N"})
    bad = df["vehicle_id"].isna() | df["repair_date"].isna() | ~df["planned"].isin(["Y", "N"])
    rep["unusable_dropped"] = int(bad.sum())
    df = df[~bad]
    for c in ("cost_usd", "downtime_days"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    n = len(df)
    df = df.drop_duplicates(subset=["repair_id"], keep="first")
    rep["duplicates_dropped"] = n - len(df)
    rep["rows_out"] = int(len(df))
    rep["unplanned"] = int((df["planned"] == "N").sum())
    return df.reset_index(drop=True), rep


def clean_vehicles(raw: pd.DataFrame) -> pd.DataFrame:
    df = normalize_columns(raw)
    df["vehicle_id"] = normalize_vehicle_id(df["vehicle_id"])
    for c in ("vehicle_type", "make", "depot", "fuel_type"):
        df[c] = df[c].astype("string").str.strip().str.lower()
    df["model_year"] = pd.to_numeric(df["model_year"], errors="coerce")
    return df.dropna(subset=["vehicle_id"]).drop_duplicates("vehicle_id")
