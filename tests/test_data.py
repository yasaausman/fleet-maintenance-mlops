"""Data tests: cleaning rules and validation checks that must fail loudly."""
import pandas as pd
import pytest

from conftest import needs_data, raw_telemetry
from fleet import clean
from fleet.config import HISTORY_MONTHS
from fleet.prepare import drop_earlier_months, prepare_month
from fleet.validate import ValidationError, check_telemetry

KNOWN = {"V001", "V002", "V003"}


@pytest.fixture(autouse=True)
def small_batches_allowed(monkeypatch):
    monkeypatch.setattr("fleet.validate.ROWS_RANGE", (1, 10_000))  # test frames are tiny


def run_checks(raw, month="2025-03"):
    df, rep = clean.clean_telemetry(raw)
    df, rep = drop_earlier_months(df, rep, month)
    return check_telemetry(df, rep, month, KNOWN)


def test_vehicle_ids_are_normalised():
    s = pd.Series(["V-037", "v120", " V005 ", "V001", "truck", None])
    assert clean.normalize_vehicle_id(s).tolist()[:4] == ["V037", "V120", "V005", "V001"]
    assert clean.normalize_vehicle_id(s).isna().tolist()[4:] == [True, True]


def test_dates_in_known_formats_parse():
    s = pd.Series(["2025-10-01", "01/10/2025", "garbage"])
    out = clean.parse_dates(s)
    assert out[0] == out[1] == pd.Timestamp("2025-10-01")
    assert pd.isna(out[2])


def test_driver_name_never_leaves_cleaning():
    df, _ = clean.clean_telemetry(raw_telemetry())
    assert "driver_name" not in df.columns


def test_255_is_a_real_oil_pressure():
    df, _ = clean.clean_telemetry(raw_telemetry())  # the fixture's oil pressure is 255.0
    assert (df["min_oil_pressure_kpa"] == 255.0).all()


def test_sentinels_and_impossible_values_become_missing():
    raw = raw_telemetry()
    raw.loc[0, "max_engine_temp_c"] = "-999"
    raw.loc[1, "max_engine_temp_c"] = "255"
    raw.loc[2, "km_today"] = "-150"
    raw.loc[3, "odometer_km"] = "615"  # below the odometer reading at last service
    df, rep = clean.clean_telemetry(raw)
    assert rep["sentinels_to_missing"] == 2
    assert df["km_today"].isna().sum() == 1
    assert rep["out_of_range_to_missing"]["odometer_below_last_service"] == 1
    assert len(df) == len(raw)  # values are blanked, rows are kept


def test_duplicates_are_dropped():
    raw = raw_telemetry()
    raw = pd.concat([raw, raw.iloc[:4]], ignore_index=True)
    raw.loc[len(raw) - 1, "vehicle_id"] = "v-1"  # same key written differently
    df, rep = clean.clean_telemetry(raw)
    assert rep["exact_duplicates_dropped"] + rep["key_conflicts_dropped"] == 4
    assert not df.duplicated(["vehicle_id", "date"]).any()


def test_fahrenheit_column_is_converted_and_sentinels_survive():
    raw = raw_telemetry()
    f = (pd.to_numeric(raw["max_engine_temp_c"]) * 9 / 5 + 32).round(1)
    f[0] = round(-999 * 9 / 5 + 32, 1)  # the October file converted the -999 code too
    raw = raw.drop(columns=["max_engine_temp_c"]).assign(max_engine_temp_f=f.astype(str))
    df, rep = clean.clean_telemetry(raw)
    assert rep["unit_conversions"] == ["max_engine_temp_f -> max_engine_temp_c"]
    assert rep["sentinels_to_missing"] == 1
    assert df["max_engine_temp_c"].dropna().between(90, 100).all()


def test_rows_resent_from_previous_month_are_dropped():
    raw = raw_telemetry(start="2025-02-27", days=6)  # Feb 27-28 + Mar 1-4
    df, rep = clean.clean_telemetry(raw)
    df, rep = drop_earlier_months(df, rep, "2025-03")
    assert rep["earlier_month_rows_dropped"] == 2 * 3
    assert (df["date"] >= "2025-03-01").all()


def test_healthy_batch_passes():
    assert run_checks(raw_telemetry()) == []


def test_missing_column_fails():
    errors = run_checks(raw_telemetry().drop(columns=["min_battery_v"]))
    assert any("missing columns" in e for e in errors)


def test_unit_change_fails():
    raw = raw_telemetry()
    raw["km_today"] = (pd.to_numeric(raw["km_today"]) / 1.609).round(1).astype(str)  # miles
    raw["max_engine_temp_c"] = (pd.to_numeric(raw["max_engine_temp_c"]) * 9 / 5 + 32).astype(str)
    errors = run_checks(raw)
    assert any("max_engine_temp_c: median" in e for e in errors)


def test_rows_after_the_month_fail():
    errors = run_checks(raw_telemetry(start="2025-03-29", days=5))  # runs into April
    assert any("outside 2025-03" in e for e in errors)


def test_too_many_missing_values_fail():
    raw = raw_telemetry()
    raw["min_oil_pressure_kpa"] = "-999"
    assert any("min_oil_pressure_kpa" in e and "missing" in e for e in run_checks(raw))


def test_validation_raises(tmp_path):
    raw = tmp_path / "raw"
    (raw / "history").mkdir(parents=True)
    t = raw_telemetry().drop(columns=["min_battery_v"])
    t.to_csv(raw / "history" / "telemetry_2025-03.csv", index=False)
    pd.DataFrame(columns=clean.REPAIR_COLUMNS).to_csv(raw / "history" / "repairs_2025-03.csv", index=False)
    pd.DataFrame({"vehicle_id": ["V001"], "vehicle_type": ["van"], "make": ["Ford"], "model_year": [2018],
                  "depot": ["East"], "fuel_type": ["diesel"]}).to_csv(raw / "history" / "vehicles.csv", index=False)
    with pytest.raises(ValidationError):
        prepare_month("2025-03", raw_dir=raw, out_dir=tmp_path / "clean")


@needs_data
@pytest.mark.parametrize("month", HISTORY_MONTHS)
def test_real_history_months_pass_validation(month, tmp_path):
    prepare_month(month, out_dir=tmp_path)


@needs_data
def test_real_october_batch_is_handled(tmp_path):
    from fleet.config import RAW
    if not (RAW / "batches" / "telemetry_2025-10.csv").exists():
        pytest.skip("October batch not downloaded")
    result = prepare_month("2025-10", out_dir=tmp_path)
    assert result["telemetry"]["unit_conversions"] == ["max_engine_temp_f -> max_engine_temp_c"]
