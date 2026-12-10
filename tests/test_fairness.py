"""Unit tests for the subgroup (fairness) metrics."""
import numpy as np
import pandas as pd

from fleet.fairness import by_subgroup, cluster_bootstrap_auc_ci, group_metrics, threshold_for_share


def test_threshold_flags_the_requested_share():
    scores = np.linspace(0, 1, 1000)
    thr = threshold_for_share(scores, 0.15)
    assert abs((scores >= thr).mean() - 0.15) < 0.01


def test_group_metrics_counts_errors():
    y = np.array([1, 1, 0, 0, 0])
    p = np.array([0.9, 0.2, 0.8, 0.1, 0.0])
    flagged = p >= 0.5                       # flags rows 0 and 2
    m = group_metrics(y, p, flagged, ["V1", "V1", "V2", "V2", "V3"])
    assert m["vehicles"] == 3 and m["rows"] == 5
    assert m["recall"] == 0.5                # 1 of 2 failures flagged
    assert m["false_alarm_rate"] == round(1 / 3, 4)
    assert m["error_rate"] == 0.4            # 1 missed + 1 needless out of 5


def test_by_subgroup_finds_a_group_the_model_ranks_worse():
    rng = np.random.default_rng(0)
    rows = []
    for depot, noise in [("good", 0.1), ("bad", 3.0)]:
        for v in range(40):
            y = rng.integers(0, 2, 20)
            rows.append(pd.DataFrame({"depot": depot, "vehicle_id": f"{depot}{v}", "label": y,
                                      "score": y + rng.normal(0, noise, 20)}))
    df = pd.concat(rows, ignore_index=True)
    df["flagged"] = df["score"] >= threshold_for_share(df["score"].to_numpy(), 0.5)
    t = by_subgroup(df, "depot", resamples=200).set_index("group")
    assert t.loc["good", "auc"] > 0.95 > t.loc["bad", "auc"]
    lo, hi = t.loc["bad", "auc_ci95"]
    assert lo <= t.loc["bad", "auc"] <= hi


def test_cluster_bootstrap_ci_is_deterministic():
    y = np.tile([0, 1], 50)
    p = y * 0.5 + np.linspace(0, 0.6, 100)
    v = np.repeat(np.arange(20), 5)
    assert cluster_bootstrap_auc_ci(y, p, v, 100) == cluster_bootstrap_auc_ci(y, p, v, 100)
