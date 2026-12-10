"""Validation: checks that fail loudly. A batch that breaks any check stops the pipeline
with a ValidationError listing every problem, and the report is written to reports/validation/."""
import json
import logging

import pandas as pd

from fleet.config import REPORTS

log = logging.getLogger("fleet.validate")


class ValidationError(Exception):
    pass


# Medians a healthy batch has (from January to June). A unit change moves the median out.
EXPECTED_MEDIANS = {
    "km_today": (40, 200),
    "avg_speed_kmh": (20, 70),
    "max_engine_temp_c": (80, 115),
    "min_oil_pressure_kpa": (180, 350),
    "min_battery_v": (11.5, 13.5),
    "min_tire_pressure_kpa": (180, 280),
    "fuel_l_per_100km": (6, 30),
    "odometer_km": (20_000, 1_000_000),
}
MAX_MISSING_SHARE = 0.15     # per numeric column, after cleaning
MAX_DROPPED_SHARE = 0.05     # rows dropped by cleaning (bad ids, bad dates, duplicates)
ROWS_RANGE = (2_000, 8_000)  # rows per monthly telemetry file
MAX_UNKNOWN_VEHICLES = 0.01
MAX_OVERLAP_SHARE = 0.25     # rows re-sent from the previous month (dropped, but capped)


def check_telemetry(df: pd.DataFrame, report: dict, month: str, known_ids: set) -> list[str]:
    errors = []
    if report["missing_columns"]:
        errors.append(f"missing columns: {report['missing_columns']}")
    if not ROWS_RANGE[0] <= report["rows_in"] <= ROWS_RANGE[1]:
        errors.append(f"row count {report['rows_in']} outside {ROWS_RANGE}")
    overlap = report.get("earlier_month_rows_dropped", 0) / max(report["rows_in"], 1)
    if overlap > MAX_OVERLAP_SHARE:
        errors.append(f"{overlap:.1%} of rows re-sent from earlier months (limit {MAX_OVERLAP_SHARE:.0%})")
    dropped = 1 - (report["rows_out"] + report.get("earlier_month_rows_dropped", 0)) / max(report["rows_in"], 1)
    if dropped > MAX_DROPPED_SHARE:
        errors.append(f"cleaning dropped {dropped:.1%} of rows (limit {MAX_DROPPED_SHARE:.0%})")
    if len(df):
        months = df["date"].dt.strftime("%Y-%m")
        if (months != month).any():
            errors.append(f"{int((months != month).sum())} rows dated outside {month}")
        if df.duplicated(["vehicle_id", "date"]).any():
            errors.append("duplicate (vehicle_id, date) keys after cleaning")
        unknown = ~df["vehicle_id"].isin(known_ids)
        if unknown.mean() > MAX_UNKNOWN_VEHICLES:
            errors.append(f"{unknown.mean():.1%} rows have vehicle ids not in vehicles.csv")
    for c, share in report["missing_share"].items():
        if share > MAX_MISSING_SHARE:
            errors.append(f"{c}: {share:.1%} missing after cleaning (limit {MAX_MISSING_SHARE:.0%})")
    for c, (lo, hi) in EXPECTED_MEDIANS.items():
        med = report["raw_medians"].get(c)
        if med is not None and not lo <= med <= hi:
            errors.append(f"{c}: median {med:.2f} outside expected {lo}-{hi} (unit change?)")
    return errors


def check_repairs(df: pd.DataFrame, report: dict, month: str) -> list[str]:
    errors = []
    if report["missing_columns"]:
        errors.append(f"repairs missing columns: {report['missing_columns']}")
    if report["unusable_dropped"] > 0.05 * max(report["rows_in"], 1):
        errors.append(f"repairs: {report['unusable_dropped']} unusable rows")
    if len(df) and (df["repair_date"].dt.strftime("%Y-%m") != month).any():
        errors.append("repairs dated outside the batch month")
    return errors


def validate_month(month, tele, tele_rep, reps, reps_rep, known_ids, write=True):
    errors = check_telemetry(tele, tele_rep, month, known_ids) + check_repairs(reps, reps_rep, month)
    result = {"month": month, "passed": not errors, "errors": errors,
              "telemetry": tele_rep, "repairs": reps_rep}
    if write:
        out = REPORTS / "validation"
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{month}.json").write_text(json.dumps(result, indent=2, default=str))
    if errors:
        for e in errors:
            log.error("validation %s: %s", month, e)
        raise ValidationError(f"{month} failed {len(errors)} check(s): " + "; ".join(errors))
    log.info("validation %s passed", month)
    return result
