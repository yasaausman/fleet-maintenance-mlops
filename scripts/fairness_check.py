"""Extra: fairness check by subgroup for the champion.

Scores every labeled vehicle-day the champion never trained on (after its train_end, up to the
newest label cutoff), applies ONE fleet-wide inspection threshold (top 15% of scores, about the
December base rate) and reports AUC and error rates per depot and per make. Depot is the proxy
column of interest: drivers mostly work out of one depot, so a depot gap is the closest this data
gets to a gap between groups of people. Writes reports/fairness.json and reports/figures/fairness_auc.png.

  python scripts/fairness_check.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fleet import registry  # noqa: E402
from fleet.fairness import by_subgroup, group_metrics, threshold_for_share  # noqa: E402
from fleet.features import FEATURES, label_cutoff  # noqa: E402

FLAG_SHARE = 0.15
COLUMNS = ["depot", "make"]


def main():
    registry.setup()
    version, tags, pipe = registry.champion()
    latest = sorted((ROOT / "data" / "processed").glob("dataset_upto_*.parquet"))[-1]
    df = pd.read_parquet(latest)
    month = latest.stem.split("_")[-1]
    cutoff = label_cutoff(pd.Period(month, "M").end_time.normalize())
    ev = df[df["labeled"] & (df["date"] > pd.Timestamp(tags["train_end"])) & (df["date"] <= cutoff)].copy()

    ev["score"] = pipe.predict_proba(ev[FEATURES])[:, 1]
    thr = threshold_for_share(ev["score"].to_numpy(), FLAG_SHARE)
    ev["flagged"] = ev["score"] >= thr

    fleet = group_metrics(ev["label"], ev["score"], ev["flagged"], ev["vehicle_id"])
    result = {"champion_version": version,
              "rows_scored": [str(ev["date"].min().date()), str(ev["date"].max().date())],
              "flag_share": FLAG_SHARE, "threshold": round(thr, 4), "fleet": fleet, "by": {}}

    fig, axes = plt.subplots(1, len(COLUMNS), figsize=(10, 4), sharey=True)
    for ax, col in zip(axes, COLUMNS):
        t = by_subgroup(ev, col)
        t["recall_gap_vs_fleet"] = (t["recall"] - fleet["recall"]).round(4)
        t["false_alarm_gap_vs_fleet"] = (t["false_alarm_rate"] - fleet["false_alarm_rate"]).round(4)
        result["by"][col] = t.to_dict(orient="records")
        lo = t["auc"] - t["auc_ci95"].str[0]
        hi = t["auc_ci95"].str[1] - t["auc"]
        ax.errorbar(t["group"], t["auc"], yerr=[lo, hi], fmt="o", color="#4C72B0", capsize=4)
        ax.axhline(fleet["auc"], color="grey", ls="--", lw=1, label=f"fleet {fleet['auc']:.3f}")
        ax.set_title(f"AUC by {col} (95% CI, vehicles resampled)", fontsize=10)
        ax.tick_params(axis="x", rotation=30)
        ax.legend(fontsize=8)
        print(f"\n== {col} ==\n" + t.drop(columns=["auc_ci95"]).to_string(index=False))
    axes[0].set_ylabel("ROC AUC")
    fig.suptitle(f"Champion v{version} on {result['rows_scored'][0]} to {result['rows_scored'][1]} (unseen rows)", fontsize=10)
    fig.tight_layout()
    out = ROOT / "reports" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "fairness_auc.png", dpi=150)

    (ROOT / "reports" / "fairness.json").write_text(json.dumps(result, indent=2))
    print(f"\nfleet: {fleet}  threshold={thr:.4f}")


if __name__ == "__main__":
    main()
