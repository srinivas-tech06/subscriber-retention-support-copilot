# Subscriber Retention & Support Copilot

## Overview

A reproducible Python backend application for Tata Play that unifies:
- **Part A — Data Foundation**: Raw data auditing, deterministic cleaning without missing-value imputation, SQLite persistence (`data/tataplay.db`), and analytical SQL reporting (`sql/queries.sql`).
- **Part B — Churn Prediction**: Point-in-time feature engineering (cutoff: March 31, 2026), leakage prevention, CV tuning, cost-based threshold optimization, and `joblib` model persistence.
- **Part C — Revenue & Risk Analytics**: K-means subscriber segmentation (`K = 4`), Ridge/Lasso next-cycle spend modelling, stability diagnostics, and top-15 revenue-at-risk prioritization.
- **Part D — Support & Retention Copilot**: Resilient `llm_client.py` over `mock_llm.py`, prompt-engineered ticket classification, Pydantic v2 structured extraction with retry, ChromaDB policy RAG (`ONNXMiniLM_L6_V2`), and SQLite+ML+RAG retention briefs (`copilot.py`).

Immutable baseline files:
- `generate_data.py` (SHA-256: `488EF67F81BC6129DF8AFD788EA3FFCFBBF47C9A584BDAE4C7505617E521D7AA`)
- `mock_llm.py` (SHA-256: `479540E09BA63011A2E603B32583AACB0339210C264BE0295A0B296B809D3FFB`)

---

## Reproduce

Run from the repository root (`Python 3.11.9`):

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe generate_data.py
.venv\Scripts\python.exe -m src.data_foundation.pipeline
.venv\Scripts\python.exe -m src.churn.pipeline
.venv\Scripts\python.exe -m src.analytics.pipeline
.venv\Scripts\python.exe -m src.support.pipeline
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Expected generator output last line:

```text
generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5
```

---

## Part A — Data Foundation: Audit, Clean, Store, Query

### 1. Missing-Value Handling Policy

No missing values were imputed in Part A. Imputation belongs inside the Part B machine learning pipeline, after the train/test split, to prevent test data from influencing training transformations.

### 2. Raw Data Audit (`src/data_foundation/audit.py`)

Machine-readable audit output: `outputs/part_a_audit.json`.

#### `data/raw/subscribers.csv` Column Audit (2,415 rows)

| Column | Pandas Dtype | Total Rows | Missing Count | Missing % |
|---|---|---:|---:|---:|
| `subscriber_id` | `object` | 2,415 | 0 | 0.00% |
| `city` | `object` | 2,415 | 0 | 0.00% |
| `plan_id` | `object` | 2,415 | 0 | 0.00% |
| `tenure_months` | `int64` | 2,415 | 0 | 0.00% |
| `age` | `float64` | 2,415 | 99 | 4.10% |
| `payment_mode` | `object` | 2,415 | 116 | 4.80% |
| `auto_renew` | `object` | 2,415 | 0 | 0.00% |
| `add_on_count` | `int64` | 2,415 | 0 | 0.00% |
| `monthly_recharge_inr` | `int64` | 2,415 | 0 | 0.00% |
| `hours_watched_per_week` | `float64` | 2,415 | 0 | 0.00% |
| `hd_hours_per_week` | `float64` | 2,415 | 0 | 0.00% |
| `sports_hours_per_week` | `float64` | 2,415 | 0 | 0.00% |
| `channels_watched` | `int64` | 2,415 | 0 | 0.00% |
| `support_calls_90d` | `int64` | 2,415 | 0 | 0.00% |
| `closure_request_logged` | `object` | 2,415 | 0 | 0.00% |
| `next_cycle_recharge_inr` | `float64` | 2,415 | 516 | 21.37% |
| `churned` | `int64` | 2,415 | 0 | 0.00% |

Subscribers audit checkpoints:
- Total rows: **2,415**
- Exact duplicate rows: **15**
- Distinct `subscriber_id`: **2,400**
- Blank `age`: **99** (0 whitespace-only, 0 non-numeric)
- `age` outside 10–100: **6**
- Blank `payment_mode`: **116**
- Distinct raw `city` spellings: **22**
- Distinct raw `auto_renew` spellings: **6**
- Blank `next_cycle_recharge_inr`: **516**

#### `data/raw/recharges.csv` Column Audit (13,055 rows)

| Column | Pandas Dtype | Total Rows | Missing Count | Missing % |
|---|---|---:|---:|---:|
| `recharge_id` | `object` | 13,055 | 0 | 0.00% |
| `subscriber_id` | `object` | 13,055 | 0 | 0.00% |
| `recharge_date` | `object` | 13,055 | 0 | 0.00% |
| `amount_inr` | `object` | 13,055 | 0 | 0.00% |
| `status` | `object` | 13,055 | 0 | 0.00% |
| `channel` | `object` | 13,055 | 0 | 0.00% |

Recharges audit checkpoints:
- Total rows: **13,055**
- Exact duplicate rows: **60**
- Distinct `recharge_id`: **12,995**
- Non-numeric `amount_inr` (e.g., `"INR 498"`): **366**
- Distinct raw `status` spellings: **6**
- Subscriber IDs absent from `subscribers.csv`: **10** (10 orphan rows)

---

### 3. Cleaning Rules & Results

#### Subscribers (`src/data_foundation/clean_subscribers.py` -> `data/clean/subscribers.csv`)
1. **Exact deduplication**: Removed **15** exact duplicate rows -> **2,400** rows remaining.
2. **City standardization**: Stripped whitespace, lowercased, and mapped `Bangalore -> Bengaluru`, `Bombay -> Mumbai`, `Madras -> Chennai`, `Calcutta -> Kolkata`, `New Delhi -> Delhi`, `Hyd -> Hyderabad`.
   - Counts: Mumbai **524**, Delhi **436**, Chennai **391**, Bengaluru **386**, Hyderabad **262**, Pune **245**, Kolkata **156**.
3. **Auto-renew normalization**: Standardized `Yes`/`Y`/`yes` -> `Yes` (**1,045**) and `No`/`N`/`no` -> `No` (**1,355**); raises an error on unrecognized values.
4. **Age validation**: Converted ages outside `10–100` inclusive to missing (`<NA>`) using nullable `Int64`. Resulting missing `age`: **104** (99 original blanks + 5 deduplicated invalid values).
5. **Missing-value preservation**: Unimputed missing counts retained — `age`: **104**, `payment_mode`: **114**, `next_cycle_recharge_inr`: **514**.
6. **Churn validation**: **514** churned subscribers out of **2,400** (**21.42%** churn rate).

#### Recharges (`src/data_foundation/clean_recharges.py` -> `data/clean/recharges.csv`)
1. **Exact deduplication**: Removed **60** exact duplicate rows -> **12,995** rows remaining.
2. **Orphan removal**: Removed **10** rows whose `subscriber_id` was absent from `data/clean/subscribers.csv` -> **12,985** rows remaining.
3. **Status normalization**: Lowercased and validated status -> `success`: **11,442**, `failed`: **1,422**, `pending`: **121**.
4. **Amount normalization & rebuild**: Parsed numeric `amount_inr`; for **364** non-numeric text entries (such as `"INR 498"`), rebuilt the exact amount from the matching subscriber's `monthly_recharge_inr` (`0` unrebuilt missing values).
5. **Date parsing**: Validated and formatted `recharge_date` as ISO `YYYY-MM-DD` for deterministic sorting.
6. **Successful total**: Total successful recharge amount = **INR 6,457,573**.

#### Plans (`src/data_foundation/clean_plans.py` -> `data/clean/plans.csv`)
- Copied `data/raw/plans.csv` unchanged (**6** rows); verified byte-for-byte (`byte_identical=True`) and DataFrame equality (`dataframe_equal=True`).

---

### 4. SQLite Database (`src/data_foundation/database.py` -> `data/tataplay.db`)

Loaded using `sqlite3` and `DataFrame.to_sql()`, preserving missing values as SQL `NULL` and storing `recharge_date` as sortable `TEXT` (`YYYY-MM-DD`):

| Table | Row Count | Schema (`column TYPE`) |
|---|---:|---|
| `plans` | 6 | `plan_id TEXT`, `plan_name TEXT`, `monthly_price_inr INTEGER`, `hd_included INTEGER`, `channel_count INTEGER` |
| `subscribers` | 2,400 | `subscriber_id TEXT`, `city TEXT`, `plan_id TEXT`, `tenure_months INTEGER`, `age INTEGER`, `payment_mode TEXT`, `auto_renew TEXT`, `add_on_count INTEGER`, `monthly_recharge_inr INTEGER`, `hours_watched_per_week REAL`, `hd_hours_per_week REAL`, `sports_hours_per_week REAL`, `channels_watched INTEGER`, `support_calls_90d INTEGER`, `closure_request_logged TEXT`, `next_cycle_recharge_inr REAL`, `churned INTEGER` |
| `recharges` | 12,985 | `recharge_id TEXT`, `subscriber_id TEXT`, `recharge_date TEXT`, `amount_inr INTEGER`, `status TEXT`, `channel TEXT` |

Verified SQL `NULL` preservation in `subscribers`: `age IS NULL` = **104**, `payment_mode IS NULL` = **114**, `next_cycle_recharge_inr IS NULL` = **514**.

---

### 5. Analytical SQL Queries (`sql/queries.sql`, runner: `src/data_foundation/run_queries.py`)

#### Q1 — Revenue by Plan (`INNER JOIN`, successful recharges only)

| Plan | Revenue INR | Average INR | Subscribers |
|---|---:|---:|---:|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

Independent pandas `groupby` verification for `Premium`:
- **SQL**: `revenue_inr = 1,471,199`, `avg_recharge_inr = 860.35`, `subscriber_count = 339`
- **Pandas**: `revenue_inr = 1,471,199`, `avg_recharge_inr = 860.35`, `subscriber_count = 339`

#### Q2 — Subscribers Who Never Successfully Recharged (`LEFT JOIN` + `IS NULL`)
- Subscribers with zero successful recharges: **76**
- Subscribers among those with `tenure_months = 0`: **68**

An `INNER JOIN` requires at least one matching row in both tables, so any subscriber without a successful recharge has no matching record on the right side and is silently dropped from the result set. Using a `LEFT JOIN` from `subscribers` to successful `recharges` retains every subscriber row and leaves the recharge columns as `NULL` when no match exists, allowing `WHERE r.recharge_id IS NULL` to isolate those 76 subscribers.

#### Q3 — Ranking Subscribers Within Each City
Subscribers with `RANK() = 1` per city:
- Bengaluru: **10** | Chennai: **10** | Delhi: **5** | Hyderabad: **5** | Kolkata: **2** | Mumbai: **6** | Pune: **4**
- `ROW_NUMBER() = 1`: **1** subscriber per city across all 7 cities.

Kolkata's first four rows:

| Subscriber | Total INR | RANK | DENSE_RANK | ROW_NUMBER |
|---|---:|---:|---:|---:|
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

**Ranking function selection**: `ROW_NUMBER()` with a deterministic tie-breaker (`ORDER BY total_inr DESC, subscriber_id ASC`) is the appropriate function when the requirement is to identify a single top spender per city because it always assigns a unique sequential rank (`1`) to exactly one row per partition. `RANK()` and `DENSE_RANK()` are unsuitable for selecting a single winner because both assign rank `1` to every tied subscriber at the maximum spend (returning 2 to 10 winners per city instead of 1).

#### Q4 — Running Total for Subscriber `TP00010`
- Successful recharge rows returned: **5**
- Final running total: **INR 2,490**

| Recharge ID | Subscriber ID | Recharge Date | Amount INR | Running Total INR |
|---|---|---|---:|---:|
| `R000053` | `TP00010` | `2025-10-15` | 498 | 498 |
| `R000055` | `TP00010` | `2025-12-15` | 498 | 996 |
| `R000056` | `TP00010` | `2026-01-15` | 498 | 1,494 |
| `R000057` | `TP00010` | `2026-02-15` | 498 | 1,992 |
| `R000058` | `TP00010` | `2026-03-13` | 498 | 2,490 |


---

## Part B — Churn Prediction You Can Trust

Run Part B end-to-end and verify all Part A + Part B tests:

```powershell
.venv\Scripts\python.exe -m src.churn.pipeline
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

### 1. Leakage Prevention & Evaluation Sequence

No imputer, scaler, encoder, model-selection process, or threshold search was fitted or selected using test rows.

Exact evaluation sequence enforced in `src/churn/pipeline.py`:
1. Split training, validation, and test sets.
2. Fit preprocessing and models using training data.
3. Perform cross-validation using training data only.
4. Evaluate models and select thresholds using validation data.
5. Freeze the selected model and threshold.
6. Evaluate once on the test set.
7. Save the selected model and test scores.

### 2. Problem Framing & Class Balance

| Question | Answer |
|---|---|
| What decision does the prediction drive? | Whether the retention desk should proactively contact a subscriber with a retention offer. |
| Who acts on the prediction? | Retention desk personnel, who prioritize subscribers likely to churn. |
| What is the exact target column? | `churned` |
| What type of target is it? | Binary categorical classification target. |
| What is the cost of a wrong prediction? | INR 1,200 for missing a subscriber who leaves; INR 300 for unnecessarily offering a deal to someone who would have stayed. |

Actual class balance computed from `data/clean/subscribers.csv`:
- Total subscribers: **2,400**
- Churned (`churned = 1`): **514** (**21.42%**)
- Non-churned (`churned = 0`): **1,886** (**78.58%**)

### 3. Feature Engineering & Observation Window (`src/churn/feature_engineering.py`)

- **Observation cutoff**: `2026-03-31` (6-month recharge window: `2025-10-01` through `2026-03-31` inclusive).
- **Recharge-derived features**:
  - `n_success_6m`: count of `status == 'success'` transactions in `[2025-10-01, 2026-03-31]` (`0` if none).
  - `n_failed_6m`: count of `status == 'failed'` transactions in `[2025-10-01, 2026-03-31]` (`0` if none).
  - `recency_days`: days between `2026-03-31` and most recent successful recharge (`NaN` when no successful recharge exists; **76** subscribers missing `recency_days`).
- **12 numeric features**: `tenure_months`, `age`, `add_on_count`, `monthly_recharge_inr`, `hours_watched_per_week`, `hd_hours_per_week`, `sports_hours_per_week`, `channels_watched`, `support_calls_90d`, `n_success_6m`, `n_failed_6m`, `recency_days`.
- **4 categorical features**: `city`, `plan_id`, `payment_mode`, `auto_renew`.
- **Excluded columns**: `subscriber_id` (identifier), `churned` (target), and leakage columns `closure_request_logged` and `next_cycle_recharge_inr`.
- **Saved modelling table**: `data/clean/churn_features.csv` (2,400 rows × 18 columns).

### 4. Three-Way Stratified Split (`src/churn/data_split.py`)

Two sequential `train_test_split` calls (`random_state=42`): `test_size=0.2` on full data, then `test_size=0.25` on the remaining 80%:

| Split | Role | Total Rows | Churners |
|---|---|---:|---:|
| Training | Fit preprocessing, models, and 5-fold CV | 1,440 | 308 |
| Validation | Compare models and select cost-optimal threshold | 480 | 103 |
| Test | Single final unbiased evaluation after selection | 480 | 103 |

### 5. Target Leakage Demonstration (`src/churn/leakage_experiment.py`)

Columns `closure_request_logged` and `next_cycle_recharge_inr` encode post-decision or future-cycle outcomes that are unavailable when proactively predicting churn on `2026-03-31` before a subscriber decides to leave. Controlled comparison with `RandomForestClassifier(n_estimators=100, random_state=42)` on the identical train/validation split:

| Experiment | Validation Accuracy | Validation Churn F1 |
|---|---:|---:|
| With leakage (`closure_request_logged`, `next_cycle_recharge_inr`) | 0.9833 | 0.9612 |
| Without leakage (16 legitimate features) | 0.8229 | 0.5143 |

The leakage model's high score relies on features recorded only after a subscriber has already initiated closure or renewed into the next billing cycle, so those signals do not exist at real prediction time. Deploying it in production would fail on live active subscribers because the model would be blind without future outcomes.

### 6. Preprocessing Without Leakage (`src/churn/preprocessing.py`)

- **Numeric pipeline**: `SimpleImputer(strategy="median")` -> `StandardScaler()`
- **Categorical pipeline**: `SimpleImputer(strategy="most_frequent")` -> `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`
- Fitted on **training rows only** (`1,440` rows); verified `0` `NaN` values remain across transformed train, validation, and test matrices:
  - Total transformed columns: **31**
  - Median `age` learned from training set: **38.0**
  - Training-fitted `tenure_months` mean: **22.6528**
  - Full-data `tenure_months` mean: **22.4600**

The training-fitted mean differs from the full-data mean because preprocessing statistics are computed strictly from the 1,440 training rows without peeking at validation or test subscribers.

### 7. Baselines, Simple Models & Depth Sweep (`src/churn/baseline_models.py`)

| Model | Training Accuracy | Validation Accuracy | Validation Precision | Validation Recall | Validation Churn F1 |
|---|---:|---:|---:|---:|---:|
| Majority-class baseline (predict all stay) | — | 0.7854 | 0.0000 | 0.0000 | 0.0000 |
| Logistic Regression (`max_iter=1000`) | — | 0.8333 | 0.6456 | 0.4951 | 0.5604 |
| Unrestricted Decision Tree (`random_state=42`) | 1.0000 | — | — | — | 0.4595 |
| Unrestricted Random Forest (`n_estimators=100, random_state=42`) | 1.0000 | — | — | — | 0.5143 |

#### Decision-Tree Depth Sweep (`max_depth = 1..10`)

| `max_depth` | Training Accuracy | Validation Churn F1 |
|---:|---:|---:|
| 1 | 0.8146 | 0.4339 |
| 2 | 0.8319 | 0.4129 |
| 3 | 0.8389 | 0.4076 |
| 4 | 0.8438 | 0.4217 |
| 5 | 0.8625 | 0.5288 |
| 6 | 0.8826 | 0.5446 |
| 7 | 0.9076 | 0.4880 |
| 8 | 0.9243 | 0.4893 |
| 9 | 0.9437 | 0.4679 |
| 10 | 0.9569 | 0.4404 |

The widening gap between rising training accuracy and falling validation F1 after depth 6 indicates overfitting, where the tree memorizes noise in the training set rather than generalizable churn patterns. Greedy decision trees are prone to overfitting because each split greedily maximizes local purity on the remaining training subset without global regularization, eventually isolating small noisy pockets of training examples.

### 8. Hyperparameter Tuning (`src/churn/model_tuning.py`)

- **CV strategy**: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on training rows only (`1,440` rows), scoring=`"f1"`, preprocessing inside the `Pipeline`.
- **Logistic Regression grid** (`C = [0.01, 0.1, 1, 10, 100]`): **5** combinations, **25** fits.
  - Best parameters: `{'classifier__C': 100}`
  - Best mean CV F1: **0.5073** | Std CV F1: **0.0352**
  - All `C >= 0.1` (`0.1`: 0.4996, `1`: 0.5031, `10`: 0.5047, `100`: 0.5073) lie within 0.01 of the best score.
- **Random Forest grid** (`n_estimators=[50, 100, 150]`, `max_depth=[3, 4, 5, 6, 8]`, `max_features=[3, 4, 5]`): **45** combinations, **225** fits.
  - Best parameters: `{'classifier__max_depth': 8, 'classifier__max_features': 5, 'classifier__n_estimators': 100}`
  - Best mean CV F1: **0.4385** | Std CV F1: **0.0614**
- **Consistency**: Logistic Regression (`std = 0.0352`) is more consistent across CV folds than Random Forest (`std = 0.0614`), which matters for deployment because lower fold-to-fold variance indicates steadier generalization across varying subscriber samples.

### 9. Cost-Based Threshold Selection & Final Test Evaluation (`src/churn/threshold_optimization.py`, `src/churn/evaluation.py`)

Cost function: `total_cost = 1200 * FN + 300 * FP`. Tested thresholds `0.10` to `0.90` in steps of `0.05` (`outputs/validation_threshold_curves.csv`). Tie-breaking rule: minimum `total_cost_inr`, breaking exact ties by lowest threshold (higher churn recall).

#### Validation Cost-Optimal Thresholds

| Model | Selected Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Validation Cost (INR) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.30 | 308 | 69 | 27 | 76 | 0.5241 | 0.7379 | 0.6129 | 53,100 |
| Logistic Regression | 0.20 | 265 | 112 | 19 | 84 | 0.4286 | 0.8155 | 0.5619 | 56,400 |

#### Final Test-Set Evaluation (Evaluated Once After Freezing Selection)

| Metric / Policy | Random Forest (`t = 0.30`) | Logistic Regression (`t = 0.20`) |
|---|---:|---:|
| TN | 310 | 275 |
| FP | 67 | 102 |
| FN | 29 | 17 |
| TP | 74 | 86 |
| Precision | 0.5248 | 0.4574 |
| Recall | 0.7184 | 0.8350 |
| F1 | 0.6066 | 0.5911 |
| Total Cost (INR) | 54,900 | 51,000 |

Reference baseline policies on the 480 test subscribers (`103` churners, `377` non-churners):
- **Policy A — No action**: `1200 * 103` = **INR 123,600**
- **Policy B — Offer everyone**: `300 * 377` = **INR 113,100**

Test-set acceptance bars for the validation-selected model (**Random Forest**, `t = 0.30`):
1. Cost `INR 54,900 <= INR 74,160` (60% of no-action cost): **PASS**
2. Recall `0.7184 >= 0.55`: **PASS**
3. F1 `0.6066 >= 0.50`: **PASS**

#### Final Model Selection & Justification

**Selected production model**: `random_forest` (`max_depth=8, max_features=5, n_estimators=100`) at probability threshold **0.30**.

Random Forest is selected strictly on validation performance because it achieved the lowest validation cost (INR 53,100 vs. INR 56,400 for Logistic Regression) while maintaining strong churn detection (73.79% validation recall and 0.6129 validation F1). Although Logistic Regression has slightly simpler linear coefficients and achieved a lower cost on the single 480-row test split, switching models based on test results would violate leakage discipline and invalidate the unbiased test estimate. For the retention desk, Random Forest at threshold 0.30 yields higher precision (52.48% test precision, 67 false positives vs. 102), avoiding wasted retention calls while cutting expected churn cost by 55.6% compared to doing nothing.

### 10. Explainability (`src/churn/evaluation.py`)

#### Random Forest Top 5 Feature Importances

| Transformed Feature | Importance | Business Interpretation |
|---|---:|---|
| `num__support_calls_90d` | 0.1961 | Repeated recent support contacts strongly signal unresolved dissatisfaction preceding churn. |
| `num__recency_days` | 0.0906 | Longer gaps since the last successful recharge indicate lapsing payment engagement. |
| `num__tenure_months` | 0.0818 | Newer subscribers have higher early-lifecycle attrition risk than established customers. |
| `num__n_success_6m` | 0.0786 | Fewer completed recharges over the past 6 months reflect weaker billing continuity. |
| `num__hd_hours_per_week` | 0.0668 | Lower weekly HD viewing engagement correlates with reduced perceived plan value. |

#### Logistic Regression Key Standardized Coefficients

| Transformed Feature | Coefficient | Sign | Business Interpretation |
|---|---:|---|---|
| `num__support_calls_90d` | +1.0747 | Positive | Each 1-SD increase in 90-day support calls substantially raises predicted churn odds. |
| `num__tenure_months` | -0.5112 | Negative | Each 1-SD increase in tenure lowers predicted churn odds as subscriber stickiness grows. |
| `num__n_failed_6m` | +0.2111 | Positive | Each 1-SD increase in failed recharges raises predicted churn odds due to payment friction. |
| `cat__auto_renew_Yes` | -1.3237 | Negative | Enabling auto-renew sharply reduces predicted churn odds compared to manual renewal. |

### 11. Model Persistence & Output Artifacts (`src/churn/model_persistence.py`)

- `outputs/churn_model.joblib`: Persisted tuned `random_forest` scikit-learn `Pipeline`; reloaded via `joblib.load` and verified to produce **bit-for-bit identical** test probabilities and predictions.
- `outputs/churn_threshold.json`: Persisted model name (`random_forest`), decision threshold (`0.3`), cost assumptions (`FN=1200, FP=300`), validation cost (`53100`), and deterministic tie-breaking rule.
- `outputs/test_scores.csv`: **480** test rows (`subscriber_id`, `churn_probability`, `churned`), `480` unique IDs, `0` missing probabilities, probabilities in `[0.006471, 0.851877]`, ground-truth `churned` labels.
- `outputs/validation_threshold_curves.csv`: Complete 17-threshold validation cost curves for both tuned models.
- `outputs/part_b_results.json`: Full machine-readable audit of all Part B metrics and checks.


---

## Part C — Segments, Spend Model and Revenue at Risk

Run Part C end-to-end and verify all Part A + Part B + Part C tests:

```powershell
.venv\Scripts\python.exe -m src.analytics.pipeline
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

### 1. K-Means Clustering (`src/analytics/segmentation.py`)

- **Population**: All **2,400** cleaned subscribers from `data/clean/subscribers.csv` (`0` missing values across clustering inputs).
- **Clustering features (3)**: `tenure_months`, `hours_watched_per_week`, `monthly_recharge_inr` (`churned`, `subscriber_id`, and `next_cycle_recharge_inr` strictly excluded).
- **Scaling**: `StandardScaler()` fitted on all 2,400 subscribers' three clustering features before fitting `KMeans(n_clusters=K, n_init=10, random_state=42)`.

#### K = 2 through K = 8 Evaluation (`outputs/kmeans_results.csv`)

| K | Inertia | Silhouette Score |
|---:|---:|---:|
| 2 | 3,728.22 | 0.4199 |
| 3 | 2,812.96 | 0.3464 |
| 4 | 2,193.93 | 0.3400 |
| 5 | 1,781.09 | 0.3434 |
| 6 | 1,502.48 | 0.3440 |
| 7 | 1,292.83 | 0.3638 |
| 8 | 1,191.42 | 0.3355 |

#### Final K Selection (`K = 4`)

`K = 4` is selected from `{3, 4, 5}` because inertia drops sharply from K=2 (3,728.22) through K=4 (2,193.93) before flattening, while K=4 separates four actionable retention personas (low-tenure at-risk, budget, regular entertainment, and high-value premium).

K=8 has lower inertia than K=2 because inertia strictly decreases as more centroids partition the feature space into smaller sub-regions. K=2 achieves the highest silhouette score (0.4199) because a coarse two-way split cleanly separates low-usage/low-spend subscribers from high-usage/high-spend subscribers at the broadest level. Neither metric alone determines the business-optimal K because minimizing inertia over-fragments segments into near-empty micro-clusters, whereas maximizing silhouette collapses distinct lifecycle cohorts (such as new vs. tenured subscribers) into overly broad buckets.

### 2. Segment Profiling, Naming & Manual Assignment (`src/analytics/segment_profiling.py`)

Cluster IDs are arbitrary K-means labels, not ordinal rankings (`churned` is used exclusively for post-hoc profiling, never during clustering).

| Segment ID | Segment Name | Designation | Subscribers | Mean Tenure (mo) | Mean Hours/Wk | Mean Recharge (INR) | Churn Count | Churn Rate | Recommended Action |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 0 | Established Budget Viewers | — | 593 | 23.58 | 7.08 | 301.33 | 133 | 22.43% | Retain with low-friction UPI auto-renew nudges and affordable regional add-ons. |
| 1 | Regular Entertainment Users | — | 543 | 34.16 | 22.24 | 559.73 | 73 | 13.44% | Encourage auto-renew adoption and cross-sell sports or HD add-on packs. |
| 2 | High-Value Premium Subscribers | **Premium** | 480 | 34.20 | 33.64 | 942.32 | 51 | 10.62% | Protect with VIP priority tech support and quarterly loyalty perks. |
| 3 | New & At-Risk Subscribers | **At-Risk** | 784 | 6.32 | 14.85 | 513.51 | 257 | 32.78% | Trigger early onboarding check-ins, auto-renew setup calls, and targeted pack trial offers. |

#### Manual New-Subscriber Assignment
- **Original input**: `tenure_months = 4.0`, `hours_watched_per_week = 15.0`, `monthly_recharge_inr = 520.0`
- **Scaled input**: `[-1.2063, -0.3226, -0.1429]`
- **Euclidean distances to centroids**:
  - Segment `3` (`New & At-Risk Subscribers`): **0.1529** (nearest)
  - Segment `0` (`Established Budget Viewers`): **1.7083**
  - Segment `1` (`Regular Entertainment Users`): **2.0937**
  - Segment `2` (`High-Value Premium Subscribers`): **3.1170**
- **Agreement check**: Manual nearest centroid (`3`) matches `kmeans.predict()` (`3`) -> `New & At-Risk Subscribers` (`manual_matches_sklearn = True`).

### 3. Collinearity Diagnostics (`src/analytics/collinearity.py`)

#### Pearson Correlation Matrix (2,400 subscribers)

| Feature | `hours_watched_per_week` | `hd_hours_per_week` | `sports_hours_per_week` | `channels_watched` | `support_calls_90d` |
|---|---:|---:|---:|---:|---:|
| `hours_watched_per_week` | 1.0000 | 0.9788 | 0.9469 | 0.9378 | 0.0058 |
| `hd_hours_per_week` | 0.9788 | 1.0000 | 0.9267 | 0.9208 | 0.0024 |
| `sports_hours_per_week` | 0.9469 | 0.9267 | 1.0000 | 0.8914 | 0.0129 |
| `channels_watched` | 0.9378 | 0.9208 | 0.8914 | 1.0000 | 0.0052 |
| `support_calls_90d` | 0.0058 | 0.0024 | 0.0129 | 0.0052 | 1.0000 |

#### Feature Pairs with `|r| > 0.9`

| Feature Pair | Pearson `r` |
|---|---:|
| `hours_watched_per_week` – `hd_hours_per_week` | 0.9788 |
| `hours_watched_per_week` – `sports_hours_per_week` | 0.9469 |
| `hours_watched_per_week` – `channels_watched` | 0.9378 |
| `hd_hours_per_week` – `sports_hours_per_week` | 0.9267 |
| `hd_hours_per_week` – `channels_watched` | 0.9208 |

*(Note: `sports_hours_per_week` – `channels_watched` is `0.8914`, below the `0.9` threshold, and is therefore excluded.)*

### 4. Spend Regression Models (`src/analytics/spend_model.py`)

- **Eligible population**: **1,886** non-churned subscribers (`churned == 0`, `0` missing values in target or features).
- **Split** (`train_test_split(test_size=0.2, random_state=42)`): **1,508** training rows / **378** test rows.
- **Target**: `next_cycle_recharge_inr`.
- **Features (7)**: `monthly_recharge_inr`, `tenure_months`, `hours_watched_per_week`, `hd_hours_per_week`, `sports_hours_per_week`, `channels_watched`, `support_calls_90d`.
- **Tuning**: `GridSearchCV(cv=5, scoring="r2")` with `StandardScaler()` inside each `Pipeline`, alpha grid `[0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]`.

| Model | Best Alpha | CV R² | Test R² | MAE (INR) | RMSE (INR) |
|---|---:|---:|---:|---:|---:|
| Linear Regression | N/A | N/A | 0.992995 | 20.1567 | 24.7015 |
| Ridge | 0.01 | 0.994115 | 0.992995 | 20.1564 | 24.7010 |
| Lasso | 0.1 | 0.994121 | 0.993025 | 20.1135 | 24.6488 |

#### Lasso Coefficients (`alpha = 0.1`)

| Standardized Feature | Coefficient | Zeroed? |
|---|---:|---|
| `monthly_recharge_inr` | 269.6000 | No |
| `tenure_months` | 0.0000 | **Yes** |
| `hours_watched_per_week` | 0.0000 | **Yes** |
| `hd_hours_per_week` | 30.9803 | No |
| `sports_hours_per_week` | 23.8672 | No |
| `channels_watched` | 0.0000 | **Yes** |
| `support_calls_90d` | -0.9309 | No |

Lasso applies an L1 penalty proportional to the sum of absolute coefficients, which forces the weakest or redundant predictors in a collinear group to exact zero while retaining a representative variable that carries the shared variance. Consequently, a zero coefficient indicates redundancy or minimal marginal predictive contribution given the remaining features, not proof that the feature has no standalone business relevance.

### 5. Coefficient Stability Experiment (`src/analytics/stability_experiment.py`)

Using 80% subsamples of the training set (`random_state = 0, 1, 2, 3, 4`) and measuring the standardized coefficient of `hours_watched_per_week` with population standard deviation (`np.std(..., ddof=0)`):

| Model | Subsample Coefficients (`k = 0..4`) | Population Std (`ddof=0`) |
|---|---|---:|
| Linear Regression | `[-5.7315, -1.7122, -4.8386, -7.7364, -4.7335]` | **1.9451** |
| Ridge (`alpha = 30`) | `[13.2598, 15.5537, 13.5812, 13.0237, 13.7861]` | **0.8955** |

Highly correlated viewing features cause ordinary least-squares matrices to become ill-conditioned, so small sample perturbations produce large, opposing swings in individual correlated coefficients. Ridge regression adds an L2 penalty to the diagonal of `X^T X`, shrinking correlated coefficients smoothly together and cutting coefficient variance across subsamples by more than half (`0.8955` vs. `1.9451`).

### 6. Revenue at Risk & Top-15 Retention Priority (`src/analytics/revenue_at_risk.py`)

- **Formula**: `revenue_at_risk_inr = churn_probability * predicted_next_recharge_inr`
- **Population scored**: All **480** test subscribers from `outputs/test_scores.csv` using the tuned Ridge (`alpha=0.01`) spend model (without using `churned` or `next_cycle_recharge_inr`). Minimum raw prediction = **INR 200.89** (`0` negative predictions, no clipping required).
- **Top-15 summary (`outputs/retention_priority.csv`)**:
  - Combined revenue at risk (top 15): **INR 8,716.53**
  - Actual churners in top 15: **12 of 15** (**80.00%**)

This priority list is built from test-set subscribers whose outcomes are already known, so it illustrates the revenue-at-risk method and is not a forward-looking evaluation.

### 7. Part C Output Files & Limitations

- `outputs/segments.csv`: Cluster ID and business segment name for all 2,400 subscribers.
- `outputs/segment_profiles.csv`: Aggregate demographic, usage, spend, and churn metrics per segment.
- `outputs/kmeans_results.csv` & `outputs/segmentation_artifacts.joblib`: K=2..8 sweep metrics plus fitted `StandardScaler` and `KMeans(K=4)`.
- `outputs/collinearity_results.json`: 5×5 Pearson correlation matrix and `|r| > 0.9` pairs.
- `outputs/spend_model_results.json` & `outputs/ridge_spend_model.joblib`: Spend model metrics, Lasso coefficients, and fitted Ridge pipeline.
- `outputs/stability_results.json`: Subsample stability coefficients and `ddof=0` standard deviations.
- `outputs/retention_priority.csv` & `outputs/part_c_results.json`: Top-15 test subscribers ranked by revenue at risk and full Part C metrics.
- **Limitations**: Spend models are trained only on retained subscribers (`churned == 0`) because `next_cycle_recharge_inr` is undefined for churned accounts; applying spend predictions to likely churners assumes their counterfactual retained spend follows the same feature relationship.


---

## Part D — Support Copilot: Prompts, Validation, Retrieval, Retention Briefs

Run Part D end-to-end and verify the complete test suite across Parts A–D:

```powershell
.venv\Scripts\python.exe -m src.support.pipeline
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

### 1. Reliable LLM Client (`llm_client.py`, `src/support/llm_demos.py`)

- **Default offline mode**: `call_llm(messages, temperature=0.0, max_tokens=300)` calls `mock_llm.post(mock_llm.URL, headers=..., json=...)` with `model="openai/gpt-4o-mini"`, `Authorization: Bearer ...`, and `Content-Type: application/json`.
- **Retry & error policy**: Retries **only** HTTP `429` up to `MAX_RETRIES = 3` using exponential backoff `0.05 * 2**n` seconds (`n = 0, 1, 2`). Raises `LLMClientError` immediately without retrying on HTTP `400`, `401`, and `404`. Logs and counts `finish_reason == "length"` truncations.
- **Live endpoint configuration (`LLM_MODE=live`)**: Setting `LLM_MODE=live` switches `call_llm` to `requests.post` against `https://openrouter.ai/api/v1/chat/completions`, reading the API key solely from `OPENROUTER_API_KEY` or `LLM_API_KEY`. No API keys are stored in source code, and no live calls are made during offline execution or grading.

#### Required Demonstrations (with `mock_llm.reset()` before each)

| Demo | Observed Result |
|---|---|
| (a) Auth & URL errors | Missing `Authorization` header -> HTTP `401`; wrong URL -> HTTP `404` |
| (b) Token truncation (`max_tokens=3`) | Returned `"I am"` with `finish_reason = "length"` |
| (c) Statelessness vs. conversation memory | Alone `"What is my name?"` -> `"I do not know your name."`; with prior `"My name is Asha."` + assistant reply -> `"Your name is Asha."` |
| (d) 30-call retry loop | `30` successful responses, `3` recovered `429` rate limits, `33` total calls to `post` |

### 2. Prompt Design & Few-Shot Ticket Classification (`src/support/ticket_classifier.py`)

Built with `ChatPromptTemplate.from_messages` and `prompt | _invoke_prompt_via_llm | StrOutputParser()` across the **146** readable tickets from `data/raw/tickets.csv` (excluding the 4 `"..."` tickets), outputting `outputs/ticket_classification.csv`.

| Prompt Variant | Valid Labels | Correct Predictions | Accuracy | Recovered 429s |
|---|---:|---:|---:|---:|
| Weak (`TICKET CLASSIFIER. Classify the ticket.`) | 0 / 146 | 0 / 146 | 0.00% | 18 |
| Strong zero-shot (role, 4 allowed labels, `only the label`, no new labels) | 146 / 146 | 123 / 146 | 84.25% | 18 |
| Few-shot (strong prompt + 13 `Ticket:`/`Label:` examples) | 146 / 146 | 142 / 146 | 97.26% | 18 |

#### Remaining Few-Shot Misclassifications (4 of 146)

| Ticket ID | Text | True Category | Few-Shot Prediction |
|---|---|---|---|
| `T0041` | `Subscriber ID TP01253. My last recharge went through fine, now I want to move to the Premium plan.` | `plan_change` | `billing` |
| `T0094` | `I want to cancel my subscription because the picture keeps freezing.` | `cancellation` | `signal` |
| `T0110` | `Subscriber ID TP00447. I do not want to cancel, but there is no signal since last night.` | `signal` | `cancellation` |
| `T0136` | `Subscriber ID TP02248. I do not want to cancel, but there is no signal since last night. Please help.` | `signal` | `cancellation` |

All four misclassified tickets share one pattern: **each mentions two intents** (either contrasting a negated/completed action with the true request, or stating a root cause alongside a cancellation request).

**Proposed fix (two sentences)**: Add explicit contrastive few-shot examples containing negated or secondary intents (such as `"I do not want to cancel, ..."` and `"recharge went through fine, now I want to move to..."`) along with a precedence rule instructing the classifier to select the primary actionable request rather than negated background context. Supplementing keyword-sensitive prompts with explicit intent-priority instructions resolves conflicting cues between cancellation, billing, and signal terms.

**Chain-of-thought trade-off (two sentences)**: Chain-of-thought prompting is worth its extra token cost on multi-step reasoning, arithmetic, or policy-eligibility tasks where intermediate deduction prevents logical errors. It is unnecessary here because ticket triage maps short customer complaints to one of four fixed labels, where concise few-shot examples already achieve 97.26% accuracy at minimal token cost.

### 3. Validated Structured Extraction (`src/support/ticket_extractor.py`)

#### Pydantic `TicketRecord` Validation Demonstrations

- String `"3"` for `urgency` is coerced to Python `int` `3` (`type="int"`).
- `urgency=9` raises `ValidationError` on field `urgency` with error type `less_than_equal` (`Input should be less than or equal to 5`).
- `category="refund"` raises `ValidationError` on field `category` with error type `literal_error`.

#### Extraction Outcomes Across All 150 Tickets (`outputs/ticket_extractions.jsonl`)

| Metric | Observed Count |
|---|---:|
| Total tickets processed | 150 |
| Valid on first attempt | 118 |
| Valid after one retry (`VALIDATION ERROR:` feedback) | 28 |
| Exhausted retries -> `manual_review` | 4 |
| Total first-attempt failures | 32 |
| — Non-JSON: chatty prose wrapper | 12 |
| — Non-JSON: unreadable `"..."` refusal | 4 |
| — Valid JSON, schema-invalid `urgency = 7` | 6 |
| — Valid JSON, schema-invalid `category` | 10 |
| Recovered HTTP `429` rate limits | 23 |
| Valid records with `wants_refund = true` | 31 |
| Valid records with `subscriber_id = null` | 75 |

**Production handling of `manual_review` tickets**: Tickets marked `manual_review` (such as the four `"..."` placeholders) are routed to a dedicated human triage queue with the original ticket ID, raw text, and validation error log rather than crashing the batch job or silently inserting corrupted records downstream.

### 4. Retrieval-Augmented Policy Assistant (`src/support/policy_rag.py`)

- **Vector store & embeddings**: In-memory `chromadb.Client()` collection configured explicitly with cosine distance (`metadata={"hnsw:space": "cosine"}`) and ChromaDB's built-in `embedding_functions.ONNXMiniLM_L6_V2()` (used instead of PyTorch `SentenceTransformerEmbeddingFunction` to run the same `all-MiniLM-L6-v2` model via `onnxruntime` without PyTorch 2.6+ dependencies). Similarity is computed as `1 - distance`.
- **Chunking (`size=400, overlap=60`, loop condition `start + overlap < len(text)`)**: **13 chunks** total — `cancellation_policy.txt`: **2**, `plan_change_policy.txt`: **3**, `recharge_and_refund_policy.txt`: **3**, `retention_offers_policy.txt`: **3**, `technical_support_policy.txt`: **2**.

#### Retrieval & Grounding Evaluation (`outputs/rag_eval.csv`)

| Metric | Observed Value |
|---|---|
| Answerable top-3 file hits | **12 / 12** |
| Answerable top-1 file hits | **12 / 12** |
| Answerable top-1 cosine similarity range | **0.3340 – 0.6366** (mean **0.5135**) |
| Unanswerable top-1 cosine similarities | **0.0694** (cricket), **-0.0466** (paneer), **0.2954** (student discount), **0.3037** (international roaming) |
| Keyword baseline (`re.findall` minus `mock_llm.STOP`) top-1 accuracy | **9 / 12** |
| Calibrated rejection threshold (midpoint of 0.3340 and 0.3037) | **0.3189** (margin: **0.0303**) |
| Grounded answerable responses containing expected fact | **12 / 12** |
| Grounded unanswerable responses returning exact fallback | **4 / 4** (`I don't have enough information to answer that.`) |
| Ungrounded responses (`POLICY ASSISTANT. Answer the question.`) | **16 / 16** identical invented reply (`"As of my last update, this is usually processed within 3 working days and the fee is typically INR 500."`) |

**Semantic search vs. keyword matching (two sentences)**: Semantic embeddings capture paraphrases and domain synonyms (such as matching *"top-up"* to *"recharge"*, *"cheaper pack"* to *"downgrade"*, and *"likely to leave"* to *"High risk"*) that exact word overlap misses when policy wording differs from customer phrasing. Among the four unanswerable questions, `"Is international roaming available on the mobile app?"` (`0.3037`, matched against `plan_change_policy.txt`) comes closest to being mistaken for answerable because it shares domain vocabulary (*"mobile app"*, *"plan"*) with legitimate Tata Play policy text.

*(Threshold margin note: The gap between the highest unanswerable similarity `0.3037` and lowest answerable similarity `0.3340` is only `0.0303`, meaning a slightly different embedding build or paraphrase could easily cross the boundary.)*

#### Chunk-Size Ablation (`400/60` vs. `200/30`)

| Metric | `400 / 60` | `200 / 30` |
|---|---:|---:|
| Total chunks | 13 | 25 |
| Expected fact present in top-3 chunks | 12 / 12 | 11 / 12 |
| Grounded answers containing expected fact | 12 / 12 | 8 / 12 |

Smaller 200-character chunks split policy rules across chunk boundaries, separating conditions from their corresponding numbers or timeframes so that neither fragment retains full sentence context. As a result, top-3 retrieval misses one complete fact (`11/12`) and the grounded extractor fails on fragmented clauses where the complete condition-to-answer sentence is broken (`8/12`).

### 5. Retention Copilot (`src/support/copilot.py`, root `copilot.py`)

Executed for all **15** subscribers in `outputs/retention_priority.csv`, reading `tenure_months` and `n_failed_6m` from `data/tataplay.db` via parameterized SQL, computing full point-in-time feature rows with the shared `compute_churn_feature_frame` helper (`None -> np.nan`), verifying 4-decimal re-scoring agreement against `outputs/churn_model.joblib`, retrieving policy context from ChromaDB, and validating every response against `RetentionBrief` and policy consistency rules (`outputs/retention_briefs.jsonl`).

- **Valid & consistent briefs**: **15 / 15** (all citing `retention_offers_policy.txt`).
- **Risk-band counts**: **High**: **14**, **Medium**: **1**, **Low**: **0** *(note: `TP01015` has probability `0.402137 >= 0.40`, placing it in `High`, while `TP01548` at `0.366243` is `Medium`)*.
- **Recommended action counts**:
  - `Offer an auto-renew setup call and a 7 day grace extension.`: **4**
  - `Offer a loyalty discount of 15 percent on the next three recharges.`: **4**
  - `Offer a free add-on pack for 2 months.`: **6**
  - `No retention offer applies; keep monitoring the account.`: **1**

#### Retention-Offer Rules Verified Against `retention_offers_policy.txt`

| Risk Band | Condition | Required Action | Observed Count |
|---|---|---|---:|
| `High` | `failed_recharges_6m >= 3` | Auto-renew setup call and 7 day grace extension | 4 |
| `High` | `failed_recharges_6m < 3` and `tenure_months >= 12` | Loyalty discount of 15 percent on next three recharges | 4 |
| `High` | `failed_recharges_6m < 3` and `tenure_months < 12` | Free add-on pack for 2 months | 6 |
| `Medium` / `Low` | Any | No retention offer applies; keep monitoring the account | 1 |

---

## Limitations and Next Steps

1. **Synthetic dataset**: All subscriber, recharge, ticket, and policy records are synthetically generated (`generate_data.py`), so real production noise, seasonal spikes, and multi-channel behavioral drift are not fully represented.
2. **Single observation window**: Models and features rely on one static six-month snapshot ending `2026-03-31` rather than rolling out-of-time backtests across multiple future cohorts.
3. **Deterministic offline mock LLM**: All Part D language tasks use `mock_llm.py` instead of a live hosted model (`LLM_MODE=live` is implemented via `requests.post` and environment variables, but not evaluated on live API traffic), so real-world phrasing variability and prompt injection robustness require live staging validation.
4. **Retrospective test-set priority list**: `outputs/retention_priority.csv` and `outputs/retention_briefs.jsonl` are built from held-out test subscribers whose actual `churned` outcomes are known; this demonstrates the end-to-end prioritization workflow and is not a prospective A/B retention evaluation.
5. **Thin retrieval rejection margin**: The `0.0303` cosine-similarity margin between the highest unanswerable query (`0.3037`) and lowest answerable query (`0.3340`) is narrow, so future policy expansions should add explicit domain-intent classification or reranking before rejecting queries.
6. **Next steps**: Conduct a prospective randomized retention pilot on live active subscribers, evaluate `LLM_MODE=live` against a staged OpenRouter endpoint with cost/latency monitoring, and add periodic data-drift and model-calibration checks.
