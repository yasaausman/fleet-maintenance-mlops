"""Unit tests: label, point-in-time features, drift, alert and promotion rules, retries."""
import numpy as np
import pandas as pd
import pytest

from conftest import raw_telemetry, repairs_frame, vehicles_frame
from fleet import clean, evaluate, features, ingest
from fleet.config import load_rules
from fleet.drift import alert, psi


def clean_tele(**kw):
    return clean.clean_telemetry(raw_telemetry(**kw))[0]


def labels_for(repairs):
    keys = pd.DataFrame({"vehicle_id": ["V001"], "date": [pd.Timestamp("2025-03-01")]})
    return features.make_labels(keys, repairs_frame(repairs)).iloc[0]


@pytest.mark.parametrize("repair_day,planned,expected", [
    ("2025-03-01", "N", 0),   # same day: not after the row
    ("2025-03-02", "N", 1),   # day 1
    ("2025-03-15", "N", 1),   # day 14
    ("2025-03-16", "N", 0),   # day 15
    ("2025-03-05", "Y", 0),   # planned service is not the target
])
def test_label_window(repair_day, planned, expected):
    assert labels_for([("V001", repair_day, planned)]) == expected


def test_label_ignores_other_vehicles():
    assert labels_for([("V002", "2025-03-03", "N")]) == 0


def test_label_cutoff():
    assert features.label_cutoff(pd.Timestamp("2025-03-31")) == pd.Timestamp("2025-03-17")


def test_features_use_only_the_past():
    """Changing tomorrow's readings or adding a future repair must not change today's features."""
    tele = clean_tele(days=10)
    reps = repairs_frame([("V001", "2025-02-10", "N")])
    base = features.build_features(tele, vehicles_frame(), reps)
    tele2 = tele.copy()
    later = tele2["date"] > "2025-03-05"
    tele2.loc[later, ["max_engine_temp_c", "active_fault_codes", "km_today"]] = [140.0, 9, 900.0]
    reps2 = pd.concat([reps, repairs_frame([("V001", "2025-03-04", "N")])], ignore_index=True)
    changed = features.build_features(tele2, vehicles_frame(), reps2)
    upto = base["date"] <= "2025-03-04"  # a repair dated 03-04 may only affect rows after 03-04
    pd.testing.assert_frame_equal(base[upto].reset_index(drop=True), changed[upto].reset_index(drop=True))


def test_prior_repair_features():
    tele = clean_tele(days=10)
    reps = repairs_frame([("V001", "2025-03-03", "N"), ("V001", "2025-03-04", "Y")])
    f = features.build_features(tele, vehicles_frame(), reps).set_index(["vehicle_id", "date"])
    assert np.isnan(f.loc[("V001", pd.Timestamp("2025-03-03")), "days_since_unplanned"])  # same day
    assert f.loc[("V001", pd.Timestamp("2025-03-05")), "days_since_unplanned"] == 2
    assert f.loc[("V001", pd.Timestamp("2025-03-05")), "unplanned_prior_90d"] == 1  # planned not counted


def test_features_exclude_personal_data():
    assert not {"driver_name", "driver_id"} & set(features.FEATURES)


def test_psi():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=5000)
    assert psi(ref, rng.normal(size=5000)) < 0.02
    assert psi(ref, rng.normal(1.0, size=5000)) > 0.25


@pytest.mark.parametrize("history,expected", [
    ([0.01, 0.02], "ok"), ([0.30, 0.12], "WARN"), ([0.40, 0.30], "ACT"),
    ([0.40, 0.01], "ok"), ([0.40], "ok"),  # one window is not enough
])
def test_alert_rule(history, expected):
    assert alert(history, warn=0.10, act=0.25, windows=2) == expected


def test_promotion_rule():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 2000)
    groups = np.repeat(np.arange(100), 20)
    noise = rng.normal(size=2000)
    champ = y + 2.0 * noise
    better = y + 0.5 * noise
    rule = load_rules()["promotion"]
    same = evaluate.paired_bootstrap_auc(y, champ, champ, groups, resamples=200)
    assert same["diff"] == 0 and not evaluate.should_promote(same, rule)
    good = evaluate.paired_bootstrap_auc(y, better, champ, groups, resamples=200)
    assert good["ci95_low"] > 0 and evaluate.should_promote(good, rule)


def test_model_family_rule():
    rule = load_rules()["model_selection"]["choose_hgb_if"]
    cv = pd.DataFrame({"logreg_auc": [0.70, 0.70, 0.70, 0.70], "hgb_auc": [0.75, 0.72, 0.69, 0.73]})
    assert evaluate.choose_family(cv, rule)[0] == "hgb"
    cv["hgb_auc"] = [0.75, 0.69, 0.69, 0.71]  # only 2 wins
    assert evaluate.choose_family(cv, rule)[0] == "logreg"


def test_read_retries_then_succeeds(tmp_path):
    f = tmp_path / "x.csv"
    f.write_text("a\n1\n")
    calls = {"n": 0}

    def flaky(path, dtype):
        calls["n"] += 1
        if calls["n"] < 3:
            raise OSError("temporary failure")
        return pd.read_csv(path, dtype=dtype)

    assert len(ingest.read_csv_with_retry(f, retries=3, delay=0, reader=flaky)) == 1
    assert calls["n"] == 3


def test_read_gives_up_and_logs(tmp_path, caplog):
    f = tmp_path / "x.csv"
    f.write_text("a\n1\n")

    def broken(path, dtype):
        raise OSError("disk error")

    with pytest.raises(ingest.IngestError):
        ingest.read_csv_with_retry(f, retries=2, delay=0, reader=broken)
    assert "giving up" in caplog.text


def test_missing_file_fails_fast(tmp_path):
    with pytest.raises(FileNotFoundError):
        ingest.read_csv_with_retry(tmp_path / "nope.csv")
