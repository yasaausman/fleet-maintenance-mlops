# Model card: fleet unplanned-repair risk (14 days)

**Model.** Predicts the probability that a vehicle has an **unplanned repair** (repair log `planned = N`) dated 1 to 14 days after a given day, from that day's telemetry and the vehicle's history up to that day. It is registered in MLflow as `fleet-unplanned-repair-14d`. The current champion is **version 2**: logistic regression inside one scikit-learn pipeline that also does imputation, scaling and one-hot encoding. Version 2 was trained on labeled rows from 2025-01-01 to 2025-11-02 and promoted after the November batch.

| Numbers (ROC AUC) | Naive rule: rank by fault codes, last 7 days | Logistic regression (champion type) | Gradient boosting |
|---|---|---|---|
| Rolling-origin CV, mean of Mar to Jun 2025 folds | 0.666 | **0.786** | 0.752 |
| Champion v1 on new data: Jul / Aug / Sep / Oct holdouts | | 0.850 / 0.829 / 0.755 / 0.804 | |
| Nov holdout: v1 vs retrained v2 | | 0.804 vs **0.817** (paired diff +0.013, 95% CI +0.002 to +0.025) | |
| Dec holdout: v2 vs retrained v3 | | **0.820** vs 0.821 (diff +0.002, CI -0.004 to +0.007, not promoted) | |

The base rate is about 12 to 13% of vehicle-days (21% in the December holdout). Average precision for logistic regression is 0.37 in CV, against a base rate near 0.11. Sources: [`reports/bootstrap.json`](../reports/bootstrap.json) and [`reports/batches/`](../reports/batches/).

**Intended use.** A maintenance planner ranks the fleet each morning and books the highest-risk vehicles for inspection first. The model is a scheduling aid: a person makes the decision.

**Must not be used for:**
- Judging, ranking, paying or disciplining **drivers**. Driver identity is not an input, and harsh-braking counts depend on routes and loads as much as on driving.
- Deciding that a vehicle is safe to drive. A low score is not a safety inspection.
- Use outside this synthetic fleet without retraining and new validation.

**Data.** Synthetic fleet data supplied by the course (not a real company):
- **History:** 200 vehicles, January to June 2025.
- **Monthly batches:** July to December 2025.
- **Size:** 51,310 vehicle-days after cleaning, 49,386 of them labeled, and 1,157 repairs (672 unplanned).
- **Known problems and what we did** (counts in [`reports/validation/`](../reports/validation/)):

| Problem | Count | What we did |
|---|---|---|
| Vehicle ids written differently (`V-037`, `v120`) | 583 | Normalised |
| `-999` and `255` missing-value codes | 595 | Set to missing |
| Impossible distances | 159 | Set to missing |
| Impossible oil pressures | 99 | Set to missing |
| Odometer below its value at last service | 50 | Set to missing |
| Exact duplicate rows | 407 | Dropped |
| Last days of August re-sent in the September file | 636 | Dropped |
| October: engine temperature in Fahrenheit (`max_engine_temp_f`) | 1 file | Converted to Celsius |
| October: day/month/year dates | 1 file | Parsed |
| July: an extra `firmware_version` column | 1 file | Dropped |

Rows in the last 14 days of the newest data have no label yet and are not used for training.

**Limits.**
- The label only sees repairs that were logged. A breakdown fixed outside the shop is invisible.
- Rows from the same vehicle are correlated, so the confidence intervals resample whole vehicles. With 200 vehicles they are still wide.
- AUC measures ranking, not calibration. Scores rose during the November and December busy season, so do not read a score as an exact probability without checking calibration.
- The model has never seen a whole year. Winter behaviour (January to February) comes from one season only.
- Logistic regression is linear: it cannot learn interactions such as "heavy load *and* old vehicle" unless they are added as features.

**PII and privacy.**
- `driver_name` is treated as personal data. It is dropped in the first cleaning step, so it never reaches the clean data, the features, the logs, the model, the API or this card.
- `driver_id` is kept in the clean data (it is pseudonymous) but is **not** a feature.
- The API rejects any field outside its schema, so a request carrying `driver_name` gets a 422 error.

**Bias and fairness risks.**
- `depot`, `vehicle_type`, `make` and vehicle age are inputs. Depots or makes with fewer vehicles get less accurate scores, and could be inspected more or less often than they should be.
- The model could also act as a proxy for the drivers who usually work at a depot.
- What we checked: permutation importance ([`reports/explainability.json`](../reports/explainability.json)) shows that depot matters little (AUC drop 0.006) next to oil pressure (0.053).
- Per-group check ([`reports/fairness.json`](../reports/fairness.json), README section 8.2), on 6,369 vehicle-days v2 never trained on, with one fleet-wide threshold (top 15% inspected):
  - **Depot (the proxy for groups of drivers):** AUC 0.79 to 0.86 with overlapping intervals. Recall is within 2 points of the fleet's 47%, and false alarms within 1 point of 7%. No gap worth acting on.
  - **Make:** Hino vans get more than twice the fleet's false alarms (16%). Chevrolets are almost never flagged, so the few Chevrolet failures were missed (recall 4%). Only 3 Chevrolet vans failed, so this is a warning, not a measurement.
- What we did not do: change the model or set per-group thresholds, because no fairness rule was written before the check. Per-make recall should be rerun monthly.

**Threat model.** See [threat_model.md](threat_model.md). In short:
- bad input: validated and rejected
- stolen model: synthetic data only, no secrets inside it
- leaked key: environment variable only, rotate it
- poisoned data: validation, drift alerts, and promotion only through the paired rule

**Monitoring.**
- **What is watched:** weekly PSI of 13 telemetry features against the champion's training window. Engine temperature is adjusted for the outside temperature, because raw engine temperature follows the season.
- **Performance:** each month, the champion's AUC on the newest labeled 14 days.
- **Alert rule** ([`rules.yaml`](../rules.yaml), committed before any comparison): ACT if the last 2 weekly windows are both at or above PSI 0.25 on any monitored feature, or if AUC drops by 0.05 or more from registration. WARN at 0.10.
- **When ACT fires:** a candidate is trained and promoted only if the 95% vehicle-cluster bootstrap CI of its AUC gain is above 0.
