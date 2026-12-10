# Fleet maintenance: unplanned-repair risk, 14 days ahead

ITS 58100 MLOps final project. The pipeline turns monthly batches of raw vehicle records into a validated, versioned dataset and a registered model. It serves the model behind an API with a key, and decides each month whether to keep the champion or retrain, using rules written down before the comparisons.

The data is **synthetic fleet data supplied by the course**. Nothing here is a finding about real vehicles or people.

- **Model card:** [docs/model_card.md](docs/model_card.md)
- **Threat model:** [docs/threat_model.md](docs/threat_model.md)
- **Decision rules:** [rules.yaml](rules.yaml)
- **Evidence:** [reports/](reports/)
- **Report and presentation:** [presentation/report.md](presentation/report.md) ([PDF](presentation/report.pdf)) and [presentation/presentation.html](presentation/presentation.html), a single-file deck: open it in a browser, use the arrow keys, and press N for presenter notes

---

## 1. Run it from a fresh clone

You need Python 3.11, git, and internet access for the pip install and the data download. Everything runs locally.

```bash
git clone https://github.com/yasaausman/fleet-maintenance-mlops.git
cd fleet-maintenance-mlops
python3.11 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt      # fully pinned lock (made from requirements.in)
```

**Get the data.** It is not in this repo. The script downloads it from the public course repo [MLOps-class/mlops-course-material](https://github.com/MLOps-class/mlops-course-material), folder `project/data`, into `data/raw/`. The original files are copied byte for byte and never edited.

```bash
python scripts/get_data.py                    # history + every batch posted so far
# or, from a local clone of the course repo:
# python scripts/get_data.py --from-local ../mlops-course-material
```

**Run the whole pipeline.** This does the bootstrap on January to June, then every batch from July to December, in order. It takes about 1 minute.

```bash
python -m fleet.pipeline all
```

To run the steps one at a time, use `python -m fleet.pipeline bootstrap`, then `python -m fleet.pipeline batch 2025-07`, and so on.

**Outputs:**
- `reports/bootstrap.json` and `reports/batches/<month>.json`: the evidence used below.
- `mlflow.db`: runs and the model registry.
- `data/clean/`: clean data, versioned with DVC.
- `logs/pipeline.log`: the pipeline log.

Run from a clean state: delete `mlflow.db` and `mlruns/` first if you ran it before.

**Tests** (data, unit, model, API):

```bash
pytest
```

**Serve the champion and call it:**

```bash
export API_KEY=$(python -c "import secrets; print(secrets.token_hex(16))")
uvicorn fleet.serve:app --port 8000
```

In a second terminal:

```bash
curl -s -X POST localhost:8000/predict -H "x-api-key: $API_KEY" -H "content-type: application/json" -d @examples/request.json
```

**Timing comparison and the extra:**

```bash
python scripts/time_serving.py --rows 500    # -> reports/serving_timing.json
python scripts/explain.py                    # -> reports/explainability.json, reports/figures/
python scripts/fairness_check.py             # -> reports/fairness.json, reports/figures/fairness_auc.png
```

To look at the runs: `mlflow ui --backend-store-uri sqlite:///mlflow.db`.

## 2. What is where

| Requirement | Where |
|---|---|
| 1. Reproducible repo | `requirements.in` → `requirements.txt` (every package pinned), section 1 above |
| 2. Ingestion | [`fleet/ingest.py`](fleet/ingest.py): reads each file with 3 retries and a growing wait. Failures are logged to `logs/pipeline.log` and raised, never swallowed. The Prefect task retries again |
| 3. Preprocessing | [`fleet/model.py`](fleet/model.py): one scikit-learn `Pipeline` (impute, scale, one-hot, classifier), fitted on training rows only. The API loads this same fitted object from MLflow |
| 4. Validation and versioning | [`fleet/clean.py`](fleet/clean.py) and [`fleet/validate.py`](fleet/validate.py) raise `ValidationError` on a bad batch. `data/clean` is versioned with DVC, one commit per batch |
| 5. Evaluation and promotion | [`fleet/evaluate.py`](fleet/evaluate.py) and [`rules.yaml`](rules.yaml): baseline, rolling-origin CV, paired vehicle-cluster bootstrap. Results are logged in MLflow |
| 6. Serving | [`fleet/serve.py`](fleet/serve.py): FastAPI with an `x-api-key` header and a Pydantic schema. Timing: [`scripts/time_serving.py`](scripts/time_serving.py) |
| 7. Tests and CI | [`tests/`](tests/) (63 tests) and [`.github/workflows/ci.yml`](.github/workflows/ci.yml). Run links in section 6 |
| 8. Orchestrated pipeline | [`fleet/pipeline.py`](fleet/pipeline.py): Prefect flows `fleet-bootstrap`, `fleet-monthly-batch` and `fleet-all` |
| 9. Drift and decision | [`fleet/drift.py`](fleet/drift.py) plus the decision logic in `batch_flow` |
| 10. Model card and threat model | [`docs/`](docs/) |
| Extra (pair) | Explainability: [`scripts/explain.py`](scripts/explain.py), section 8 |
| Second extra | Fairness check by subgroup: [`fleet/fairness.py`](fleet/fairness.py), [`scripts/fairness_check.py`](scripts/fairness_check.py), section 8.2 |

## 3. Data: what we found and what we did

**The target.** For a vehicle on a day: is there an unplanned repair (`planned = N`) dated **1 to 14 days later**? Rows in the last 14 days of the newest batch have no complete label yet. They are kept for monitoring but never used for training ([`fleet/features.py`](fleet/features.py)).

**Features (point in time).** A row's features use only:
- that day's readings
- 7-day rolling means up to and including that day
- days and km since the last service
- vehicle age, type, make, depot and fuel type
- unplanned repairs dated **strictly before** that day

`driver_name` and `driver_id` are never features. A test checks that changing future rows does not change past features.

**Cleaning rules.** Every rule is counted per month in [`reports/validation/`](reports/validation/). Totals for 2025:

| Problem found | Rule | Count |
|---|---|---|
| Vehicle ids written as `V-037`, `v120`, ` V005 ` | Normalise to `V037` | 583 |
| `-999` in sensor columns, `255` in engine temperature (sensor codes for "no reading") | Set to missing. 255 is **not** treated as missing for oil pressure, where 255 kPa is a normal value | 595 |
| Negative or over-1,000 km daily distance | Set to missing | 159 |
| Impossible oil pressure (<50 kPa) | Set to missing | 99 |
| Odometer lower than at the last service | Set odometer to missing | 50 |
| Exact duplicate rows | Drop | 407 |
| September file re-sends August 27 to 31 (identical after cleaning) | Drop rows dated before the batch month. Capped at 25% of a batch | 636 |
| July adds `firmware_version` (and doubles some rows by version) | Drop the unknown column, then the duplicates | 1 column |
| **October**: engine temperature arrives as `max_engine_temp_f` (Fahrenheit, codes converted too) and dates as `01/10/2025` | Convert to °C and round to 0.1, which restores the `-999`/`255` codes exactly. Parse day/month/year | 1 file |
| Driver names with extra spaces and capitals | Not cleaned: **dropped** in the first step (personal data) | all |
| Repair types in mixed case, `planned` with spaces | Lower-case and strip; upper-case and strip | all |

Missing values left after cleaning are imputed (median plus a "was missing" flag) **inside** the model pipeline, so serving does exactly the same.

**Validation fails loudly** ([`fleet/validate.py`](fleet/validate.py)) when a batch has any of these:
- missing columns
- a row count outside 2,000 to 8,000
- more than 5% of rows dropped
- rows dated outside the month
- duplicate keys
- unknown vehicle ids
- more than 15% missing in any column
- a column median outside its expected band, which catches unit changes

The **October batch failed** on its first run, with the decision "fix the data". The evidence is in [`reports/batches/2025-10_validation_failed.json`](reports/batches/2025-10_validation_failed.json). We added the Fahrenheit rule, plus a test for it, and reran.

**Versioning and rollback.** Every pipeline run snapshots `data/clean` with DVC, and each batch has its own commit of `data/clean.dvc`. To roll back to the data as it was after the July batch:

```bash
git checkout <commit of "Batch 2025-07"> -- data/clean.dvc && dvc checkout data/clean
git checkout HEAD -- data/clean.dvc && dvc checkout data/clean     # back to latest
```

We tested this: 12 months of files go to 7 and back. The DVC cache is local, so on a fresh clone older versions are rebuilt by rerunning the pipeline up to that month. Cleaning is deterministic.

## 4. Model and promotion rule

The rules are in [`rules.yaml`](rules.yaml), first committed in `aa6a5dd` at 00:26 on 2026-12-10:
- before any model was trained or compared
- before the October to December files were downloaded (00:29)

**Choosing the model.** We used rolling-origin CV on January to June: test on each of March to June, and train on labeled rows ending 14 days before the test month. The rule: use gradient boosting only if it beats logistic regression by at least 0.01 mean AUC **and** wins at least 3 of 4 folds. Otherwise keep the simpler logistic regression.

**Monthly decision:**

| Outcome | Decision |
|---|---|
| Validation failed | fix the data |
| Alert ok or WARN | wait |
| Alert ACT | retrain |

**Retrain:**
- **Holdout:** the newest 14 labeled days, which neither model has seen.
- **Candidate:** trained on every labeled row before the holdout.
- **Comparison:** both models score the same rows. Then 1,000 bootstrap resamples of whole vehicles (rows of one vehicle are not independent).
- **Promote** only if the **95% CI of the AUC gain is entirely above 0**.

**Alert rule:**
- Compute PSI per week of the new batch against the champion's training window, on 13 features.
- **ACT** if the last 2 weekly windows are both at or above 0.25 on any feature. **WARN** at 0.10.
- **Also ACT** if the champion's holdout AUC drops by 0.05 or more from its registration AUC.
- **Not monitored:** ambient temperature and odometer, which change every month by nature.
- **Engine temperature** is monitored after removing the ambient-temperature effect. Raw engine temperature follows the weather: Jan to Jun vs Jul to Sep gave PSI 0.4 to 1.1 with nothing wrong. Adjusted, it was below 0.04.

## 5. Serving

- **Endpoints:**
  - `GET /health`: no key needed.
  - `POST /predict`: one vehicle-day.
  - `POST /predict_batch`: up to 5,000 rows.
- **Input validation:** every numeric field has the same physical range as cleaning, may be null (the pipeline imputes it), and the id must match `^V\d{3}$`. Unknown fields such as `driver_name` are rejected with 422.
- **API key:** a wrong or missing key returns 401, and the app will not start without `API_KEY`.

Timing, 500 rows on one laptop ([`reports/serving_timing.json`](reports/serving_timing.json)):

| Way of scoring | Time for 500 rows | Rows per second |
|---|---|---|
| In-process batch (`predict_proba`) | 2.3 ms | ~216,000 |
| API, one batch call | 12.7 ms | ~39,000 |
| API, one call per row | 1,002 ms (median 1.9 ms per call, p95 2.3 ms) | ~500 |

Almost all of the per-row cost is HTTP and validation overhead, not the model. The nightly fleet ranking (about 150 vehicles) should be sent as one batch call.

## 6. Tests and CI

`pytest` runs 63 tests. CI downloads the real data, so the real-data tests run too.

| Kind | Files | What they test |
|---|---|---|
| Data | [`tests/test_data.py`](tests/test_data.py) | Every cleaning rule. Validation failing on missing columns, unit changes, out-of-month rows and missing values. Real history months pass. The real October file is converted |
| Unit | [`tests/test_unit.py`](tests/test_unit.py) | Label window (day 0 no, day 1 yes, day 14 yes, day 15 no, planned no). Features use only the past. PSI. Alert and promotion rules. Retries |
| Model | [`tests/test_model.py`](tests/test_model.py) | Learns a known signal, handles missing values and unseen categories, deterministic. On real data: AUC ≥ 0.70 and beats the naive rule |
| API | [`tests/test_api.py`](tests/test_api.py) | Key required, bad input and personal data rejected, single and batch predictions |
| Unit (extra) | [`tests/test_fairness.py`](tests/test_fairness.py) | Subgroup metrics: the inspection threshold flags the requested share, recall / false-alarm / error rates on a hand-checked case, a group the model ranks worse is found, the vehicle-cluster bootstrap is deterministic |

**CI runs:**
- **Red run:** [run 48492787641](https://github.com/yasaausman/fleet-maintenance-mlops/actions/runs/48492787641), commit `db291d5`. The fairness tests were pushed before the code they test, so collection fails with `ModuleNotFoundError: No module named 'fleet.fairness'`.
- **Green run:** [run 48492942451](https://github.com/yasaausman/fleet-maintenance-mlops/actions/runs/48492942451), commit `52838ac`. The next commit adds `fleet/fairness.py`, and all 63 tests pass on the real course data.
- Earlier green run on the 59-test version: [run 48490154621](https://github.com/yasaausman/fleet-maintenance-mlops/actions/runs/48490154621).

## 7. Results and decisions

### 7.1 Baseline vs champion, on the same data

Rolling-origin CV on 2025 data ([`reports/bootstrap.json`](reports/bootstrap.json), MLflow run `bootstrap-model-selection`). The two "mean" columns are averages over the 4 folds.

| Test month | Positive rate | Naive rule: fault codes, 7 days | **Logistic regression** | Gradient boosting |
|---|---|---|---|---|
| Mar | 10.4% | 0.658 | **0.804** | 0.752 |
| Apr | 11.6% | 0.646 | **0.738** | 0.705 |
| May | 13.2% | 0.668 | **0.763** | 0.740 |
| Jun | 7.4% | 0.694 | **0.840** | 0.812 |
| **Mean AUC** | | 0.666 | **0.786** | 0.752 |
| Mean average precision | | | **0.369** | 0.312 |

- **The rule kept logistic regression.** Gradient boosting won 0 of 4 folds, with a mean gain of -0.034.
- **The naive rule** (rank vehicles by recent fault codes) is a reference we added after `rules.yaml`. It takes part in no decision.
- **Comparison method:** a paired comparison, with every model scored on the same test rows in each fold.

### 7.2 Each batch: what the drift check found and what we decided

Each row comes from [`reports/batches/<month>.json`](reports/batches/), which also holds the weekly PSI tables and MLflow run ids. "Holdout" is the newest 14 labeled days.

| Batch | Validation | Drift (worst weekly PSI) | Alert | Champion AUC on holdout | Decision |
|---|---|---|---|---|---|
| Jul | pass (new `firmware_version` column dropped) | oil pressure 0.04 | ok | v1: 0.850 | **wait** |
| Aug | pass | oil pressure 0.09 | ok | v1: 0.829 | **wait** |
| Sep | pass (636 re-sent August rows dropped) | oil pressure 0.06 | ok | v1: 0.755 (drop 0.03 < 0.05) | **wait** |
| Oct | **failed** first: `max_engine_temp_c` missing (Fahrenheit) | | | | **fix the data**: conversion rule added, rerun |
| Oct (rerun) | pass | engine temp excess 0.03 | ok | v1: 0.804 | **wait** |
| Nov | pass | **cargo load 1.88**, km/day 0.37, engine hours 0.27 | **ACT** | v1: 0.804 | **retrain**: candidate 0.817, gain +0.013, 95% CI [+0.002, +0.025], **promoted to v2** |
| Dec | pass | cargo load 1.52, km/day 0.36 | **ACT** | v2: 0.820 | **retrain**: candidate 0.821, gain +0.002, 95% CI [-0.004, +0.007], **not promoted, v2 kept** |

**The shift.** From November the vans work harder:
- median km per day: about 90 → 125
- engine hours: 3.0 → 3.9
- harsh braking: doubled
- cargo load: 40% → 60%
- unplanned repairs: about 50 to 60 a month → 68 in November and 92 in December

The champion's ranking held up (AUC 0.80), but a model that had seen early November ranked better, so the rule promoted it. In December the shift was still there, but retraining on 4 more weeks gave no clear gain, so the rule kept v2.

The December alert stays ACT because v2's reference window (January to early November) is mostly pre-shift. Taking the busy season as the new normal is a human decision the rules do not make.

### 7.3 What the system cannot do

- **It does not know the season is a season.** The model saw November and December only once. If the busy season repeats, it has no memory of last year's.
- **Labels are only as good as the repair log.** A repair logged late, or not at all, looks like a healthy vehicle.
- **Last-14-days blind spot.** The newest rows cannot be evaluated until 14 more days of repairs arrive, so a sudden drop in quality shows up 2 weeks late.
- **Scores are rankings, not calibrated probabilities.** The base rate moved from about 12% to 21% in December.
- **Wide intervals.** 200 vehicles is a small number of independent units. A gain under about 0.01 AUC cannot be told apart from noise.
- **Thin subgroups.** Per-depot and per-make results are in section 8.2. Depots look even, but some makes have so few failures (Chevrolet: 3 failing vehicles) that their numbers cannot be trusted, and with one fleet-wide threshold the model almost never flags them.
- **The API trusts its caller for features.** It does not compute the rolling 7-day features itself; the caller must send them.
- **The API is not safe on a public network:** plain HTTP, a single shared key, no rate limiting.

## 8. Extras

### 8.1 Explainability (pair extra)

[`scripts/explain.py`](scripts/explain.py) computes permutation importance for champion v2 on the December holdout (2025-12-04 to 12-17, rows it never trained on): how much AUC drops when one column is shuffled, 20 repeats. Direction comes from the logistic-regression coefficients. Outputs: [`reports/explainability.json`](reports/explainability.json) and the chart below.

![feature importance](reports/figures/feature_importance.png)

**Top drivers, with a domain sanity check:**

| Driver | AUC drop | Direction | Sanity check |
|---|---|---|---|
| Low 7-day oil pressure | 0.053 | lower → more risk | Makes sense: low oil pressure warns of engine wear or leaks |
| Vehicle age | 0.016 | older → more risk | Makes sense |
| Fuel use | 0.014 | higher → more risk | Makes sense: a struggling engine burns more |
| 7-day engine temperature | 0.010 | higher → more risk | Makes sense |
| 7-day battery voltage | 0.009 | lower → more risk | Makes sense |
| Ambient temperature | 0.014 | colder → more risk | Plausible: cold starts and batteries. It may also stand in for the November/December busy season, which came with colder weather |
| 7-day km per day | 0.006 | more km → slightly *less* risk | **Does not match domain sense.** A likely explanation: vehicles that are about to fail, or already off the road, drive less. We report it rather than hide it |
| Fault codes, 7 days | 0.001 | more → more risk | Smaller than expected: the naive fault-code rule alone gets AUC 0.67, but the other sensors carry most of the same signal |
| Depot | 0.006 | | Low |

### 8.2 Fairness check by subgroup (second extra)

[`scripts/fairness_check.py`](scripts/fairness_check.py) scores every labeled vehicle-day that champion v2 never trained on: 2025-11-03 to 2025-12-17, 6,369 rows from 200 vehicles. It then applies the planner's real decision, **one fleet-wide threshold** that sends the top 15% of scores to inspection. For each group it reports:
- AUC, with a 95% CI from resampling whole vehicles (as in the promotion rule)
- **recall**: the share of vehicle-days that do fail within 14 days that get inspected
- **false-alarm rate**: the share of healthy vehicle-days that get inspected anyway
- **error rate**: missed failures plus needless inspections, over all rows

Outputs: [`reports/fairness.json`](reports/fairness.json) and the chart below. The logic is in [`fleet/fairness.py`](fleet/fairness.py), with tests in [`tests/test_fairness.py`](tests/test_fairness.py).

![AUC by depot and make](reports/figures/fairness_auc.png)

**Depot** is the column we care about most. Drivers mostly work out of one depot, so a depot gap is the closest this data comes to a gap between groups of people.

| Depot | Vehicles | Failure rate | AUC [95% CI] | Recall | False alarms | Error rate |
|---|---|---|---|---|---|---|
| east | 49 | 22.5% | 0.789 [0.717, 0.870] | 45.1% | 7.4% | 18.1% |
| north | 49 | 20.1% | 0.861 [0.817, 0.909] | 49.2% | 6.5% | 15.4% |
| south | 50 | 19.1% | 0.815 [0.742, 0.883] | 48.8% | 7.4% | 15.8% |
| west | 52 | 15.3% | 0.858 [0.814, 0.900] | 45.5% | 8.1% | 15.2% |
| **fleet** | 200 | 19.1% | **0.828** | **47.2%** | **7.4%** | **16.1%** |

**Make** (equipment, not people, but it decides which vans get looked at):

| Make | Vehicles (with a failure) | Failure rate | AUC [95% CI] | Recall | False alarms |
|---|---|---|---|---|---|
| chevrolet | 13 (3) | 6.5% | 0.587 [0.166, 0.982] | **3.6%** | 0.7% |
| ford | 44 (22) | 14.0% | 0.805 [0.713, 0.883] | 38.6% | 6.3% |
| freightliner | 28 (23) | 27.5% | 0.839 [0.791, 0.890] | 55.1% | 10.1% |
| hino | 19 (14) | 23.7% | 0.842 [0.729, 0.933] | 63.8% | **16.4%** |
| isuzu | 24 (19) | 23.5% | 0.841 [0.798, 0.894] | 50.6% | 11.8% |
| mercedes | 24 (13) | 17.5% | 0.860 [0.793, 0.922] | 41.5% | 5.8% |
| ram | 33 (26) | 23.7% | 0.779 [0.702, 0.860] | 41.3% | 4.9% |
| toyota | 15 (6) | 10.8% | 0.849 [0.681, 0.993] | 54.7% | 4.6% |

**What the gaps mean:**
- **Depots: no gap worth acting on.** Recall is within 2 points of the fleet in every depot, and false alarms within 1 point. East ranks a little worse (AUC 0.79), but its interval overlaps every other depot's.
- **Makes: the model has learned which makes break more, and the threshold follows it.** Hino vans are inspected needlessly more than twice as often as the fleet average (16% vs 7%). Chevrolets are almost never flagged (0.9% of their rows), so the few Chevrolet failures were nearly all missed: recall 4% against 47%.
- **The Chevrolet number is too thin to trust.** Only 3 Chevrolet vans failed in this window, and the AUC interval runs from 0.17 to 0.98. It is a warning, not a measurement.
- **What we did not do:** change the model or set per-group thresholds. Our rules in `rules.yaml` say nothing about fairness, and adding a rule after seeing the result would be the kind of after-the-fact decision the rules exist to prevent.
- **What we recommend instead:** planners should not read a low score on a low-risk make as "safe", and per-make recall should be rerun each month until there are enough failures to measure it.

## 9. Team

**My part:** each partner writes 2 to 3 sentences: which parts of the pipeline they built, which files, and one thing they learned from the other person's half.

- **Yasaa Usman Ahmad Khan:** I built the core pipeline with Claude Code (see my AI disclosure): ingestion, cleaning and validation ([`fleet/ingest.py`](fleet/ingest.py), [`fleet/clean.py`](fleet/clean.py), [`fleet/validate.py`](fleet/validate.py)), features and labels ([`fleet/features.py`](fleet/features.py)), training, the promotion rule and the registry ([`fleet/model.py`](fleet/model.py), [`fleet/evaluate.py`](fleet/evaluate.py), [`fleet/registry.py`](fleet/registry.py), [`rules.yaml`](rules.yaml)), the drift check ([`fleet/drift.py`](fleet/drift.py)), the Prefect flows ([`fleet/pipeline.py`](fleet/pipeline.py)), the API ([`fleet/serve.py`](fleet/serve.py)), DVC versioning, CI and the explainability extra ([`scripts/explain.py`](scripts/explain.py), section 8.1). From Blas's half I learned that a model can rank every group about equally well and still treat groups differently once one fleet-wide threshold is applied: the threshold follows each make's failure rate, so Hino vans get twice the false alarms and Chevrolet failures are nearly all missed.
- **Blas Moreno Laguna:** I built the fairness check by subgroup ([`fleet/fairness.py`](fleet/fairness.py), [`scripts/fairness_check.py`](scripts/fairness_check.py), [`tests/test_fairness.py`](tests/test_fairness.py), section 8.2), ran the fresh-clone test, produced the red and green CI runs, and made the presentation. From Yasaa's half I learned why the confidence intervals resample whole vehicles instead of rows: rows from one van are not independent, so row-level intervals would look far more certain than they are. I reused the same bootstrap for the per-group AUCs.

**AI disclosure:** each person writes their own paragraph.

- **Yasaa Usman Ahmad Khan:** I used Claude Code (Anthropic's AI coding assistant) for this project. It wrote most of the code, tests and documents in this repo from the course handout and dataset guide, and ran the pipeline. TODO: add what you reviewed, changed or decided yourself.
- **[Partner name]:** TODO.
