"""Model comparison: rolling-origin CV for model selection, and a paired vehicle-cluster
bootstrap for champion vs candidate. Rules come from rules.yaml."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from fleet import model


def auc(y, p) -> float:
    return float(roc_auc_score(y, p)) if len(set(y)) == 2 else float("nan")


def rolling_origin_cv(df: pd.DataFrame, kinds: list[str], folds: list[str], gap_days: int) -> pd.DataFrame:
    """For each test month: train on labeled rows dated at least `gap_days` before it, test on the
    month. The gap means no training label looks into the test month."""
    rows = []
    lab = df[df["labeled"]]
    for month in folds:
        start = pd.Period(month, "M").start_time
        train = lab[lab["date"] < start - pd.Timedelta(days=gap_days)]
        test = lab[lab["date"].dt.strftime("%Y-%m") == month]
        row = {"test_month": month, "train_rows": len(train), "test_rows": len(test),
               "test_positive_rate": round(float(test["label"].mean()), 4),
               # Naive reference, not a candidate: rank vehicles by recent fault codes.
               "fault_rule_auc": round(auc(test["label"], test["active_fault_codes_7d"].fillna(0)), 4)}
        for k in kinds:
            p = model.predict_proba(model.fit(k, train), test)
            row[f"{k}_auc"] = round(auc(test["label"], p), 4)
            row[f"{k}_ap"] = round(float(average_precision_score(test["label"], p)), 4)
        rows.append(row)
    return pd.DataFrame(rows)


def choose_family(cv: pd.DataFrame, rule: dict) -> tuple[str, dict]:
    gain = cv["hgb_auc"] - cv["logreg_auc"]
    summary = {"mean_gain": round(float(gain.mean()), 4), "wins": int((gain > 0).sum()),
               "folds": len(gain)}
    ok = (summary["mean_gain"] >= rule["mean_gain_at_least"]
          and summary["wins"] >= rule["wins_at_least"])
    return ("hgb" if ok else "logreg"), summary


def paired_bootstrap_auc(y, p_cand, p_champ, groups, resamples=1000, seed=42) -> dict:
    """Resample whole vehicles (rows of one vehicle are not independent), score both models on
    the same resampled rows, and return the AUC difference (candidate - champion) with a 95% CI."""
    y, p_cand, p_champ, groups = map(np.asarray, (y, p_cand, p_champ, groups))
    rng = np.random.default_rng(seed)
    ids = np.unique(groups)
    idx_by = {g: np.flatnonzero(groups == g) for g in ids}
    diffs = []
    for _ in range(resamples):
        idx = np.concatenate([idx_by[g] for g in rng.choice(ids, size=len(ids), replace=True)])
        if len(set(y[idx])) < 2:
            continue
        diffs.append(roc_auc_score(y[idx], p_cand[idx]) - roc_auc_score(y[idx], p_champ[idx]))
    diffs = np.array(diffs)
    return {"candidate_auc": round(auc(y, p_cand), 4), "champion_auc": round(auc(y, p_champ), 4),
            "diff": round(auc(y, p_cand) - auc(y, p_champ), 4),
            "ci95_low": round(float(np.percentile(diffs, 2.5)), 4),
            "ci95_high": round(float(np.percentile(diffs, 97.5)), 4),
            "resamples": int(len(diffs)), "rows": int(len(y)), "vehicles": int(len(ids))}


def should_promote(result: dict, rule: dict) -> bool:
    assert rule["promote_if"] == "ci95_low > 0", "rules.yaml promote_if changed; update the code"
    return result["ci95_low"] > 0
