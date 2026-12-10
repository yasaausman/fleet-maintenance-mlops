"""Orchestrated pipeline (Prefect). Two flows:

  bootstrap  history (Jan-Jun): ingest + validate every month, choose the model family by the
             rolling-origin rule, train, register version 1 as champion.
  batch M    one monthly batch: ingest + validate M, version the clean data (DVC), drift and
             performance check, then wait or retrain; a candidate is promoted only by the rule.

  python -m fleet.pipeline bootstrap
  python -m fleet.pipeline batch 2025-07
  python -m fleet.pipeline all          # bootstrap + every batch found in data/raw, in order
"""
import json
import logging
import subprocess
import sys

import mlflow
import pandas as pd
from prefect import flow, task

from fleet import evaluate, model, prepare, registry
from fleet.config import BATCH_MONTHS, HISTORY_MONTHS, RAW, REPORTS, ROOT, load_rules
from fleet.drift import drift_report
from fleet.features import label_cutoff
from fleet.logs import setup_logging
from fleet.validate import ValidationError

log = logging.getLogger("fleet.pipeline")


@task(retries=2, retry_delay_seconds=2)
def ingest_and_validate(month: str) -> dict:
    # ValidationError is not worth retrying: the same file fails the same way.
    return prepare.prepare_month(month)


@task
def version_clean_data(message: str):
    """Snapshot data/clean with DVC. Commit data/clean.dvc afterwards to keep the version;
    `git checkout <commit> data/clean.dvc && dvc checkout` rolls back to it."""
    r = subprocess.run([sys.executable, "-m", "dvc", "add", "data/clean"], cwd=ROOT,
                       capture_output=True, text=True)
    if r.returncode != 0:
        log.warning("dvc add failed (%s); data is not versioned for: %s", r.stderr.strip(), message)
    else:
        log.info("dvc snapshot of data/clean: %s", message)


@task
def build_dataset(months: list[str]) -> pd.DataFrame:
    return prepare.build_dataset(months)


def _write(name: str, obj: dict):
    out = REPORTS / name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(obj, indent=2, default=str))


@flow(name="fleet-bootstrap")
def bootstrap_flow():
    rules = load_rules()
    for m in HISTORY_MONTHS:
        ingest_and_validate(m)
    version_clean_data("history 2025-01..2025-06")
    df = build_dataset(HISTORY_MONTHS)
    sel = rules["model_selection"]
    registry.setup()
    with mlflow.start_run(run_name="bootstrap-model-selection") as run:
        cv = evaluate.rolling_origin_cv(df, sel["candidates"], sel["folds"], sel["gap_days"])
        kind, summary = evaluate.choose_family(cv, sel["choose_hgb_if"])
        for _, r in cv.iterrows():
            for k in sel["candidates"]:
                mlflow.log_metric(f"{k}_auc_{r.test_month}", r[f"{k}_auc"])
        mlflow.log_metrics({f"{k}_mean_auc": float(cv[f"{k}_auc"].mean()) for k in sel["candidates"]})
        mlflow.log_params({"chosen": kind, **{f"rule_{k}": v for k, v in sel["choose_hgb_if"].items()}})
        mlflow.log_text(cv.to_csv(index=False), "rolling_origin_cv.csv")
        reg_auc = float(cv[f"{kind}_auc"].mean())
        if reg_auc < sel["minimum_auc"]:
            raise RuntimeError(f"{kind} mean CV AUC {reg_auc:.3f} below minimum {sel['minimum_auc']}")
        train = df[df["labeled"]]
        pipe = model.fit(kind, train)
        version = registry.log_and_register(pipe, train, {
            "kind": kind, "train_start": train["date"].min().date(), "train_end": train["date"].max().date(),
            "registration_auc": round(reg_auc, 4), "data_upto": HISTORY_MONTHS[-1], "reason": "bootstrap"})
        registry.set_champion(version)
        mlflow.set_tags({"stage": "bootstrap", "model_version": version})
    result = {"step": "bootstrap", "mlflow_run_id": run.info.run_id, "chosen": kind,
              "selection": summary, "cv": cv.to_dict(orient="records"), "champion_version": version,
              "registration_auc": round(reg_auc, 4),
              "train_window": [str(train["date"].min().date()), str(train["date"].max().date())]}
    _write("bootstrap.json", result)
    log.info("bootstrap: chose %s (%s), champion v%s", kind, summary, version)
    return result


@flow(name="fleet-monthly-batch")
def batch_flow(month: str):
    rules = load_rules()
    registry.setup()
    try:
        ingest_and_validate(month)
    except ValidationError as e:
        _write(f"batches/{month}_validation_failed.json", {"month": month, "decision": rules["decision"]["validation_failed"],
                                         "validation_errors": str(e)})
        raise
    version_clean_data(f"batch {month}")
    months = [m for m in HISTORY_MONTHS + BATCH_MONTHS if m <= month]
    df = build_dataset(months)

    champ = registry.champion()
    if champ is None:
        raise RuntimeError("no champion registered; run `python -m fleet.pipeline bootstrap` first")
    version, tags, champ_model = champ
    ref = df[(df["date"] >= tags["train_start"]) & (df["date"] <= tags["train_end"])]
    cur = df[df["date"].dt.strftime("%Y-%m") == month]
    drift = drift_report(ref, cur, rules)

    # Performance on the newest 14 labeled days (labels need 14 days of repairs to exist).
    cutoff = label_cutoff(pd.Period(month, "M").end_time.normalize())
    hold = df[df["labeled"] & (df["date"] > cutoff - pd.Timedelta(days=14)) & (df["date"] <= cutoff)]
    assert hold["date"].min() > pd.Timestamp(tags["train_end"]), "holdout overlaps champion training"
    p_champ = model.predict_proba(champ_model, hold)
    champ_auc = evaluate.auc(hold["label"], p_champ)
    drop = float(tags["registration_auc"]) - champ_auc
    perf_act = drop >= rules["alert"]["performance_act_if"]["auc_drop_at_least"]
    status = "ACT" if (drift["status"] == "ACT" or perf_act) else drift["status"]

    result = {"month": month, "champion_version": version, "drift": drift,
              "holdout": {"from": str(hold["date"].min().date()), "to": str(hold["date"].max().date()),
                          "rows": len(hold), "positive_rate": round(float(hold["label"].mean()), 4)},
              "champion_holdout_auc": round(champ_auc, 4), "champion_registration_auc": float(tags["registration_auc"]),
              "performance_alert": perf_act, "alert_status": status}

    with mlflow.start_run(run_name=f"batch-{month}") as run:
        mlflow.log_metrics({"champion_holdout_auc": champ_auc, "auc_drop": drop,
                            **{f"psi_max_{k}": v for k, v in drift["worst_psi"].items()}})
        mlflow.log_dict(drift, "drift.json")
        mlflow.set_tags({"month": month, "alert_status": status, "champion_version": version})
        if status != "ACT":
            result["decision"] = rules["decision"]["ok_or_warn"]
        else:
            train = df[df["labeled"] & (df["date"] <= cutoff - pd.Timedelta(days=14))]
            cand = model.fit(tags["kind"], train)
            p_cand = model.predict_proba(cand, hold)
            b = rules["promotion"]["bootstrap"]
            cmp_ = evaluate.paired_bootstrap_auc(hold["label"], p_cand, p_champ, hold["vehicle_id"],
                                                 b["resamples"], b["seed"])
            promote = evaluate.should_promote(cmp_, rules["promotion"])
            new_version = registry.log_and_register(cand, train, {
                "kind": tags["kind"], "train_start": train["date"].min().date(),
                "train_end": train["date"].max().date(), "registration_auc": cmp_["candidate_auc"],
                "data_upto": month, "reason": f"retrain after {month} alert"})
            if promote:
                registry.set_champion(new_version)
            mlflow.log_metrics({"candidate_holdout_auc": cmp_["candidate_auc"], "auc_diff": cmp_["diff"],
                                "auc_diff_ci95_low": cmp_["ci95_low"], "auc_diff_ci95_high": cmp_["ci95_high"]})
            mlflow.set_tags({"candidate_version": new_version, "promoted": promote})
            result.update({"comparison": cmp_, "candidate_version": new_version, "promoted": promote,
                           "decision": "retrain: candidate promoted" if promote
                           else "retrain: candidate not better, champion kept"})
        mlflow.set_tag("decision", result["decision"])
        result["mlflow_run_id"] = run.info.run_id
    _write(f"batches/{month}.json", result)
    log.info("%s: alert=%s decision=%s", month, status, result["decision"])
    return result


@flow(name="fleet-all")
def all_flow():
    bootstrap_flow()
    for m in BATCH_MONTHS:
        if (RAW / "batches" / f"telemetry_{m}.csv").exists():
            batch_flow(m)


def main(argv=None):
    setup_logging()
    argv = argv or sys.argv[1:]
    if argv[:1] == ["bootstrap"]:
        bootstrap_flow()
    elif argv[:1] == ["batch"] and len(argv) == 2:
        batch_flow(argv[1])
    elif argv[:1] == ["all"]:
        all_flow()
    else:
        print(__doc__)
        sys.exit(2)


if __name__ == "__main__":
    main()
