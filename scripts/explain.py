"""Extra: explainability for the champion. Permutation importance (how much holdout AUC drops when
one input column is shuffled) on the newest labeled holdout, plus the logistic-regression
coefficients for direction. Writes reports/explainability.json and reports/figures/feature_importance.png.

  python scripts/explain.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fleet import registry  # noqa: E402
from fleet.features import FEATURES, label_cutoff  # noqa: E402


def main():
    registry.setup()
    version, tags, pipe = registry.champion()
    latest = sorted((ROOT / "data" / "processed").glob("dataset_upto_*.parquet"))[-1]
    df = pd.read_parquet(latest)
    month = latest.stem.split("_")[-1]
    cutoff = label_cutoff(pd.Period(month, "M").end_time.normalize())
    hold = df[df["labeled"] & (df["date"] > cutoff - pd.Timedelta(days=14)) & (df["date"] <= cutoff)]
    hold = hold[hold["date"] > pd.Timestamp(tags["train_end"])]  # rows the champion never saw

    r = permutation_importance(pipe, hold[FEATURES], hold["label"], scoring="roc_auc",
                               n_repeats=20, random_state=0, n_jobs=1)
    imp = (pd.DataFrame({"feature": FEATURES, "auc_drop_mean": r.importances_mean,
                         "auc_drop_std": r.importances_std})
           .sort_values("auc_drop_mean", ascending=False).round(4))

    # Direction from the logistic-regression coefficients (inputs are standardised, so they compare).
    pre, clf = pipe.named_steps["pre"], pipe.named_steps["clf"]
    coefs = pd.Series(clf.coef_[0], index=pre.get_feature_names_out())
    coefs.index = coefs.index.str.replace(r"^(num|cat)__", "", regex=True)
    imp["coef_sign"] = imp["feature"].map(lambda f: None if f not in coefs else ("+" if coefs[f] > 0 else "-"))

    top = imp.head(12).iloc[::-1]
    out = ROOT / "reports" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(top["feature"], top["auc_drop_mean"], xerr=top["auc_drop_std"], color="#4C72B0")
    ax.set_xlabel("drop in holdout AUC when the column is shuffled")
    ax.set_title(f"Champion v{version}: permutation importance\nholdout {hold['date'].min().date()} to {hold['date'].max().date()}", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "feature_importance.png", dpi=150)

    result = {"champion_version": version, "holdout_rows": len(hold),
              "holdout": [str(hold["date"].min().date()), str(hold["date"].max().date())],
              "importance": imp.to_dict(orient="records")}
    (ROOT / "reports" / "explainability.json").write_text(json.dumps(result, indent=2))
    print(imp.head(12).to_string(index=False))


if __name__ == "__main__":
    main()
