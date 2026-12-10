"""Subgroup check: does the champion rank and flag vehicles equally well across depots and makes?

Per subgroup we report AUC (with a 95% CI from resampling whole vehicles, as in the promotion
rule) and the error rates of the planner's real decision: "inspect the vehicles in the top
`flag_share` of scores". A group whose recall is far below the fleet's gets its failing vehicles
missed more often; a group whose false-alarm rate is far above gets more needless inspections.
"""
import numpy as np
import pandas as pd

from fleet.evaluate import auc


def threshold_for_share(scores: np.ndarray, flag_share: float) -> float:
    """Score above which `flag_share` of rows are flagged (one fleet-wide threshold for everyone)."""
    return float(np.quantile(scores, 1 - flag_share))


def group_metrics(y, p, flagged, vehicle) -> dict:
    y, p, flagged, vehicle = map(np.asarray, (y, p, flagged, vehicle))
    pos, neg = y == 1, y == 0
    return {
        "vehicles": int(len(np.unique(vehicle))),
        "rows": int(len(y)),
        "positive_rate": round(float(y.mean()), 4),
        "auc": round(auc(y, p), 4),
        "flag_rate": round(float(flagged.mean()), 4),
        # recall: share of vehicle-days that do fail within 14 days that the planner inspects
        "recall": round(float(flagged[pos].mean()), 4) if pos.any() else float("nan"),
        # false-alarm rate: share of vehicle-days with no failure that are inspected anyway
        "false_alarm_rate": round(float(flagged[neg].mean()), 4) if neg.any() else float("nan"),
        # error rate: wrong calls (missed failures + needless inspections) over all rows
        "error_rate": round(float((flagged != (y == 1)).mean()), 4),
    }


def cluster_bootstrap_auc_ci(y, p, vehicle, resamples=1000, seed=42) -> tuple[float, float]:
    """95% CI of AUC, resampling whole vehicles (their rows are not independent)."""
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p), "v": np.asarray(vehicle)})
    groups = [g for _, g in df.groupby("v")]
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(resamples):
        pick = rng.integers(0, len(groups), len(groups))
        s = pd.concat([groups[i] for i in pick])
        if s["y"].nunique() == 2:
            stats.append(auc(s["y"], s["p"]))
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def by_subgroup(df: pd.DataFrame, column: str, score_col="score", flag_col="flagged",
                resamples=1000, seed=42) -> pd.DataFrame:
    rows = []
    for value, g in df.groupby(column, dropna=False):
        m = {"group": str(value), **group_metrics(g["label"], g[score_col], g[flag_col], g["vehicle_id"])}
        m["auc_ci95"] = cluster_bootstrap_auc_ci(g["label"], g[score_col], g["vehicle_id"], resamples, seed)
        rows.append(m)
    return pd.DataFrame(rows).sort_values("group").reset_index(drop=True)
