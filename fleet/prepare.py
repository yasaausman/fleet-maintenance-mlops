"""Ingest -> clean -> validate one month, then write data/clean/{telemetry,repairs}_{month}.parquet.
Also builds the feature + label table from every cleaned month."""
import logging

import pandas as pd

from fleet import clean, features, ingest, validate
from fleet.config import CLEAN, PROCESSED, RAW

log = logging.getLogger("fleet.prepare")


def vehicles(raw_dir=RAW) -> pd.DataFrame:
    return clean.clean_vehicles(ingest.load_vehicles(raw_dir))


def drop_earlier_months(tele: pd.DataFrame, rep: dict, month: str):
    """Batches can re-send the last days of the previous month (September repeats August 27-31,
    identical after cleaning). The earlier month's file is the source of truth, so those rows go."""
    before = tele["date"] < pd.Period(month, "M").start_time
    rep["earlier_month_rows_dropped"] = int(before.sum())
    if before.any():
        log.warning("%s: dropping %d rows dated before the batch month (re-sent)", month, before.sum())
    tele = tele[~before].reset_index(drop=True)
    rep["rows_out"] = int(len(tele))
    return tele, rep


def prepare_month(month: str, raw_dir=RAW, out_dir=CLEAN) -> dict:
    tele_raw, reps_raw = ingest.load_month(month, raw_dir)
    tele, tele_rep = clean.clean_telemetry(tele_raw)
    tele, tele_rep = drop_earlier_months(tele, tele_rep, month)
    reps, reps_rep = clean.clean_repairs(reps_raw)
    known = set(vehicles(raw_dir)["vehicle_id"])
    result = validate.validate_month(month, tele, tele_rep, reps, reps_rep, known)  # raises if bad
    out_dir.mkdir(parents=True, exist_ok=True)
    tele.to_parquet(out_dir / f"telemetry_{month}.parquet", index=False)
    reps.to_parquet(out_dir / f"repairs_{month}.parquet", index=False)
    log.info("%s: telemetry %d -> %d rows, repairs %d (%d unplanned)", month,
             tele_rep["rows_in"], tele_rep["rows_out"], reps_rep["rows_out"], reps_rep["unplanned"])
    return result


def load_clean(months: list[str], clean_dir=CLEAN):
    tele = pd.concat([pd.read_parquet(clean_dir / f"telemetry_{m}.parquet") for m in months],
                     ignore_index=True)
    reps = pd.concat([pd.read_parquet(clean_dir / f"repairs_{m}.parquet") for m in months],
                     ignore_index=True)
    return tele, reps


def build_dataset(months: list[str], raw_dir=RAW, clean_dir=CLEAN) -> pd.DataFrame:
    """Features for every row in `months`, plus `label` and `labeled` (False for rows whose
    14-day window is not complete yet)."""
    tele, reps = load_clean(months, clean_dir)
    df = features.build_features(tele, vehicles(raw_dir), reps)
    df["label"] = features.make_labels(df, reps)
    last_day = (pd.Period(months[-1], "M").end_time).normalize()
    df["labeled"] = df["date"] <= features.label_cutoff(last_day)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PROCESSED / f"dataset_upto_{months[-1]}.parquet", index=False)
    return df
