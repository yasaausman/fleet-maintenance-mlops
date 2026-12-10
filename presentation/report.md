# Fleet maintenance MLOps: project report

**ITS 58100 MLOps final project.** Yasaa Usman Ahmad Khan and Blas Moreno Laguna.
Repository: <https://github.com/yasaausman/fleet-maintenance-mlops> (branch `main`, commit `1ab32aa`).
Data: synthetic fleet data supplied by the course. Nothing here is a finding about real vehicles or people.

---

## 1. Summary

A company runs about 200 delivery vans. Each morning a maintenance planner needs to know which vans are likely to need an **unplanned repair in the next 14 days**, so they can be serviced before they break down.

We built the system around that prediction:
- a pipeline that turns each monthly batch of raw records into validated, versioned data and a registered model
- an API that serves the model
- a monthly decision (wait, retrain, or fix the data) driven by rules committed before any comparison

| Question | Answer |
|---|---|
| Champion | Logistic regression inside one scikit-learn pipeline, **version 2** in MLflow |
| Champion vs baseline | Mean CV AUC **0.786**, against **0.666** for a naive fault-code rule and 0.752 for gradient boosting, on the same folds |
| Drift caught | **November**: cargo load PSI 1.87, km/day 0.37, engine hours 0.27, so the alert said ACT |
| Decisions | Jul to Oct: wait. October first run: **fix the data**. Nov: retrain and **promote v2** (gain +0.013, 95% CI [+0.002, +0.025]). Dec: retrain, **keep v2** (CI [-0.004, +0.007]) |
| Reproducible | A fresh clone reruns everything in **1 min 28 s** and gives identical numbers (only MLflow run IDs differ) |
| Tests and CI | **63 tests**. A red run and a green run are linked in the README |
| Extras | Explainability (permutation importance) and a **fairness check by depot and make** |

## 2. Problem and data

**Target.** For a vehicle on a day: is there an unplanned repair (`planned = N`) dated 1 to 14 days later? The last 14 days of the newest batch have no complete label yet. They are kept for monitoring and never used for training.

**Inputs.** Each month brings three files:
- a vehicles table: type, make, depot, fuel, purchase date
- daily telemetry: distance, engine hours, temperatures, pressures, fault codes, cargo load
- a repair log

History covers January to June 2025, and batches cover July to December. After cleaning there are 51,310 vehicle-days (49,386 labeled) and 1,157 repairs, of which 672 are unplanned.

**Point-in-time features.** A row's features use only:
- that day's readings
- 7-day rolling means up to that day
- days and km since the last service
- vehicle attributes
- unplanned repairs dated **strictly before** that day

A test checks that changing future rows never changes past features. `driver_name` and `driver_id` are never features.

## 3. The system

```
course repo ──► get_data.py ──► data/raw (byte-for-byte copies)
                                   │
          Prefect flow fleet-monthly-batch (one per month)
                                   ▼
 ingest (3 retries, logged) ─► clean (counted rules) ─► validate (fails loudly) ─► DVC snapshot
                                   ▼
 features + labels ─► drift check (weekly PSI) ─► alert rule ─► decision
                                                                    │
                                 retrain? ─► candidate vs champion, paired cluster bootstrap
                                   ▼
                       MLflow registry (alias "champion") ─► FastAPI /predict (API key)
```

| Requirement | Where |
|---|---|
| 1 Reproducible repo | `requirements.txt` (fully pinned lock); a fresh-clone run tested on 2026-12-10 |
| 2 Ingestion | `fleet/ingest.py`: 3 retries with a growing wait, failures logged and raised; the Prefect task retries too |
| 3 Preprocessing | `fleet/model.py`: one `Pipeline` (impute, scale, one-hot, classifier), fitted on training rows only, and served as the same object |
| 4 Validation and versioning | `fleet/clean.py` and `fleet/validate.py`; `data/clean` is in DVC with one commit per batch, and rollback was tested |
| 5 Evaluation and promotion | `fleet/evaluate.py` and `rules.yaml` (committed before any model was trained): baseline, rolling-origin CV, paired vehicle-cluster bootstrap, all in MLflow |
| 6 Serving | `fleet/serve.py`: FastAPI, `x-api-key`, a Pydantic schema with physical ranges, unknown fields rejected. Timing in `scripts/time_serving.py` |
| 7 Tests and CI | 63 tests (data, unit, model, API, fairness) and `.github/workflows/ci.yml` |
| 8 Orchestration | `fleet/pipeline.py`: Prefect flows `fleet-bootstrap`, `fleet-monthly-batch` and `fleet-all` |
| 9 Drift and decision | `fleet/drift.py` and the decision logic in `batch_flow` |
| 10 Model card and threat model | `docs/model_card.md` and `docs/threat_model.md` |

## 4. Data quality: what we found and what we did

| Problem | Rule | Count (2025) |
|---|---|---|
| Vehicle ids written as `V-037`, `v120`, ` V005 ` | Normalise to `V037` | 583 |
| `-999` in sensors, `255` in engine temperature ("no reading" codes) | Set to missing (255 is a normal oil-pressure value, so it is kept there) | 595 |
| Negative or over-1,000 km daily distance | Set to missing | 159 |
| Oil pressure below 50 kPa | Set to missing | 99 |
| Odometer below its value at the last service | Set to missing | 50 |
| Exact duplicate rows | Drop | 407 |
| September re-sends August 27 to 31 | Drop rows dated before the batch month | 636 |
| July adds `firmware_version` | Drop the column, then the duplicates it caused | 1 column |
| **October**: `max_engine_temp_f` (Fahrenheit) and day/month/year dates | Convert to °C (this restores the codes exactly) and parse the dates | 1 file |
| Driver names | **Dropped** in the first step as personal data | all |

**Validation fails loudly** when a batch has any of these:
- missing columns
- a row count outside 2,000 to 8,000
- more than 5% of rows dropped
- rows dated outside the month
- duplicate keys
- unknown vehicle ids
- more than 15% missing in any column
- a column median outside its expected band, which catches unit changes

The **October batch failed** on its first run, with the decision "fix the data". The evidence is in `reports/batches/2025-10_validation_failed.json`. We added the Fahrenheit rule and a test, then reran.

## 5. Model selection and the promotion rule

The rules were committed in `aa6a5dd` at 00:26 on 2026-12-10:
- before any model was trained
- before the October to December files were downloaded

| Test month | Positive rate | Naive rule (fault codes, 7 days) | **Logistic regression** | Gradient boosting |
|---|---|---|---|---|
| Mar | 10.4% | 0.658 | **0.804** | 0.752 |
| Apr | 11.6% | 0.646 | **0.738** | 0.705 |
| May | 13.2% | 0.668 | **0.763** | 0.740 |
| Jun | 7.4% | 0.694 | **0.840** | 0.812 |
| **Mean AUC** | | 0.666 | **0.786** | 0.752 |

- **Rule:** gradient boosting replaces logistic regression only if it gains at least 0.01 mean AUC **and** wins at least 3 of 4 folds.
- **Result:** it won 0 folds, with a mean gain of -0.034, so the simpler model is the champion.

**Monthly rule:**

| Outcome | Decision |
|---|---|
| Validation failed | fix the data |
| Alert ok or WARN | wait |
| Alert ACT | retrain |

**Retrain:**
- **Holdout:** the newest 14 labeled days.
- **Candidate:** trained on every labeled row before the holdout.
- **Comparison:** both models score the same rows, then 1,000 bootstrap resamples of whole vehicles.
- **Promote** only if the 95% CI of the AUC gain is entirely above 0.

## 6. Drift and the monthly decisions

**Alert rule:**
- Compute PSI per week against the champion's training window, on 13 features.
- **ACT** if the last 2 weekly windows are both at or above 0.25 on any feature, or if holdout AUC drops by 0.05 or more. **WARN** at 0.10.
- Engine temperature is monitored after removing the ambient-temperature effect. Raw engine temperature follows the weather, which gave PSI 0.4 to 1.1 between seasons with nothing wrong.

![Weekly PSI](figures/psi_weekly.png)

| Batch | Validation | Worst weekly PSI | Alert | Champion AUC (holdout) | Decision |
|---|---|---|---|---|---|
| Jul | pass | oil pressure 0.04 | ok | v1 0.850 | wait |
| Aug | pass | oil pressure 0.09 | ok | v1 0.829 | wait |
| Sep | pass (636 re-sent rows dropped) | oil pressure 0.06 | ok | v1 0.755 | wait |
| Oct | **fail** (Fahrenheit) | | | | **fix the data** |
| Oct rerun | pass | engine temp excess 0.03 | ok | v1 0.804 | wait |
| Nov | pass | **cargo load 1.87**, km/day 0.37, engine hours 0.27 | **ACT** | v1 0.804 | **retrain**: candidate 0.817, gain +0.013, CI [+0.002, +0.025], **promoted to v2** |
| Dec | pass | cargo load 1.52, km/day 0.36 | **ACT** | v2 0.820 | **retrain**: candidate 0.821, gain +0.002, CI [-0.004, +0.007], **v2 kept** |

**The shift.** From November the vans work harder:
- median km per day: about 90 → 125
- engine hours: 3.0 → 3.9
- harsh braking: doubled
- cargo load: 40% → 60%
- unplanned repairs: about 50 to 60 a month → 68 in November and 92 in December

The champion's ranking held up, but a model that had seen early November ranked better, so the rule promoted it. In December the extra four weeks gave no clear gain. The alert stays at ACT because v2's reference window is mostly from before the shift. Accepting the busy season as the new normal is a decision for a person, not for the rules.

## 7. Serving

The API has three endpoints:
- `GET /health`: no key needed.
- `POST /predict`: one vehicle-day.
- `POST /predict_batch`: up to 5,000 rows.

Every request is checked against the same physical ranges as cleaning. Ids must match `^V\d{3}$`, unknown fields such as `driver_name` are rejected with 422, and a wrong or missing key gets 401.

| Way of scoring 500 rows | Time | Rows per second |
|---|---|---|
| In-process `predict_proba` | 2.3 ms | ~216,000 |
| API, one batch call | 12.7 ms | ~39,000 |
| API, one call per row | 1,002 ms (median 1.9 ms per call) | ~500 |

Almost all of the per-row cost is HTTP and validation overhead. The nightly ranking should be sent as one batch call.

## 8. Tests and CI

There are 63 tests:
- **data:** every cleaning rule, the validation failures, and the real October file
- **unit:** the label window, point-in-time features, PSI, the alert and promotion rules, retries
- **model:** learns a known signal, handles missing values, deterministic; on real data, AUC ≥ 0.70 and better than the naive rule
- **API:** key required, bad input and personal data rejected
- **fairness metrics**

CI installs the pinned environment, downloads the real course data, and runs `pytest`.

- **Red run:** <https://github.com/yasaausman/fleet-maintenance-mlops/actions/runs/48492787641>. The fairness tests were pushed before the module they test, so collection fails with `ModuleNotFoundError`.
- **Green run:** <https://github.com/yasaausman/fleet-maintenance-mlops/actions/runs/48492942451>. 63 passed.

## 9. Extras

### 9.1 Explainability

We measured permutation importance for v2 on the December holdout, which it never trained on.

![Feature importance](figures/feature_importance.png)

| Driver | AUC drop | Direction | Domain check |
|---|---|---|---|
| Low 7-day oil pressure | 0.053 | lower → riskier | Makes sense |
| Vehicle age | 0.016 | older → riskier | Makes sense |
| Fuel use | 0.014 | higher → riskier | Makes sense: a struggling engine burns more |
| Ambient temperature | 0.014 | colder → riskier | Plausible, but may stand in for the busy season |
| 7-day km per day | 0.006 | more km → slightly *less* risk | **Against intuition.** Vans close to failing, or off the road, may drive less |

### 9.2 Fairness check by subgroup

We scored 6,369 vehicle-days that v2 never trained on (2025-11-03 to 12-17). One fleet-wide threshold sends the top 15% of scores to inspection.

![AUC by subgroup](figures/fairness_auc.png)

**Depots** are the proxy for groups of drivers:
- AUC is 0.79 to 0.86, and the intervals overlap.
- Recall is within 2 points of the fleet's 47%, and false alarms within 1 point of 7%.
- **No gap worth acting on.**

**Makes:**
- Hino vans get more than twice the fleet's false-alarm rate (16%).
- Chevrolets are almost never flagged (0.9% of their rows), so their failures were missed: recall 4%.
- Only 3 Chevrolet vans failed, and the AUC interval runs from 0.17 to 0.98, so this is a **warning, not a measurement**.

We did not change the model or the thresholds, because no fairness rule was written in advance. We recommend that planners do not read a low score on a low-risk make as "safe", and that the check is rerun every month.

## 10. What the system cannot do

- **It has seen the busy season once.** If the season repeats, it has no memory of last year's.
- **Labels are only as good as the repair log.** A repair that was never logged looks like a healthy vehicle.
- **A 14-day blind spot.** The newest rows cannot be scored for quality until their repairs arrive.
- **Rankings, not probabilities.** Scores are not calibrated, and the base rate moved from about 12% to 21% in December.
- **Wide intervals.** 200 vehicles are few independent units, so a gain under about 0.01 AUC is noise.
- **Thin subgroups.** Some makes have too few failures to measure.
- **The API trusts its caller to send the rolling features**, and it is not safe on a public network: plain HTTP, one shared key, no rate limit.
- **It must not be used to judge drivers.**

## 11. Status and what is left before the freeze

| Item | Status |
|---|---|
| All 10 core requirements | Done, and checked by a fresh-clone run and CI |
| Pair extra | Done (explainability), plus a second extra (fairness) |
| Red and green CI links | Done (README section 6) |
| "My part" paragraphs | Both written |
| **AI disclosure, Blas** | **Open.** Each person must write their own paragraph |
| **AI disclosure, Yasaa** | **Open.** It still has a TODO sentence |
| **Tag `final`** | **Open.** Push it after the disclosures: `git tag final && git push origin final` |
