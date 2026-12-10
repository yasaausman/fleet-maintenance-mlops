"""Model tests: the pipeline object learns a known signal, handles messy input, and on the real
data beats the naive fault-code rule."""
import numpy as np
import pandas as pd
import pytest

from conftest import needs_data, synthetic_features
from fleet import evaluate, model
from fleet.config import HISTORY_MONTHS, RAW
from fleet.features import FEATURES, NUMERIC_FEATURES


@pytest.fixture(scope="module")
def data():
    return synthetic_features(4000, seed=0), synthetic_features(2000, seed=1)


@pytest.mark.parametrize("kind", ["logreg", "hgb"])
def test_learns_known_signal(data, kind):
    train, test = data
    p = model.predict_proba(model.fit(kind, train), test)
    assert ((p >= 0) & (p <= 1)).all()
    assert evaluate.auc(test["label"], p) > 0.70


def test_one_object_does_preprocessing_and_prediction(data):
    pipe = model.fit("logreg", data[0])
    assert list(pipe.named_steps) == ["pre", "clf"]


def test_handles_missing_values_and_unseen_categories(data):
    pipe = model.fit("logreg", data[0])
    row = data[1].head(2).copy()
    row[NUMERIC_FEATURES] = np.nan
    row["make"] = "brand-new-make"
    p = model.predict_proba(pipe, row)
    assert np.isfinite(p).all()


def test_deterministic(data):
    a = model.predict_proba(model.fit("hgb", data[0]), data[1])
    b = model.predict_proba(model.fit("hgb", data[0]), data[1])
    np.testing.assert_allclose(a, b)


def test_feature_order_is_fixed(data):
    pipe = model.fit("logreg", data[0])
    shuffled = data[1][list(reversed(FEATURES))]
    np.testing.assert_allclose(model.predict_proba(pipe, shuffled), model.predict_proba(pipe, data[1]))


@needs_data
def test_real_data_beats_naive_rule(tmp_path, monkeypatch):
    """Train on January-May, test on June: the model must beat ranking by recent fault codes."""
    import fleet.prepare as prep
    monkeypatch.setattr(prep, "PROCESSED", tmp_path)
    for m in HISTORY_MONTHS:
        prep.prepare_month(m, out_dir=tmp_path)
    df = prep.build_dataset(HISTORY_MONTHS, raw_dir=RAW, clean_dir=tmp_path)
    lab = df[df["labeled"]]
    train = lab[lab["date"] < pd.Timestamp("2025-06-01") - pd.Timedelta(days=14)]
    test = lab[lab["date"] >= "2025-06-01"]
    p = model.predict_proba(model.fit("logreg", train), test)
    model_auc = evaluate.auc(test["label"], p)
    rule_auc = evaluate.auc(test["label"], test["active_fault_codes_7d"].fillna(0))
    assert model_auc >= 0.70
    assert model_auc > rule_auc
