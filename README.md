# Data Mining — EDA, Data Preparation & AutoML (Part 1) and Agentic EDA (Part 2)

SJSU CMPE 255 · Fall 2026. All notebooks are **executed** (outputs saved). Code was written with a coding agent (Claude Code); every step is explained in the notebooks' markdown cells.

## 🎥 Video walkthroughs (code walkthrough + user journey, ≤5 min each; hosted on Google Drive)
| Assignment | Video |
|---|---|
| Part 1(i) Tabular – NYC Airbnb | [▶ Watch video](https://drive.google.com/file/d/16SFea7OADSkW9Wo2aI04VHpwc40ORcYE/view?usp=sharing) |
| Part 1(ii) Time series – PJM energy | [▶ Watch video](https://drive.google.com/file/d/1H3FTV_oc-l7CcH1BNgMXrRqaslPBIu0t/view?usp=sharing) |
| Part 2 Agentic EDA – Melbourne housing | [▶ Watch video](https://drive.google.com/file/d/1hjmvFEdmXH3lDD6tN26DRMTPloK0grl3/view?usp=sharing) |

Read-aloud scripts: [VIDEO_GUIDE.md](VIDEO_GUIDE.md).

## Repository map
| Path | What |
|---|---|
| [part1_tabular_airbnb/01_airbnb_eda_cleaning_automl.ipynb](part1_tabular_airbnb/01_airbnb_eda_cleaning_automl.ipynb) | Part 1(i) – NYC Airbnb 2019 (mixed numeric / categorical / text / date / geo) |
| [part1_timeseries_energy/02_pjme_energy_timeseries_eda_automl.ipynb](part1_timeseries_energy/02_pjme_energy_timeseries_eda_automl.ipynb) | Part 1(ii) – PJM hourly energy load 2002-2018 |
| [part2_agentic_eda/03_agentic_eda_melbourne_housing.ipynb](part2_agentic_eda/03_agentic_eda_melbourne_housing.ipynb) | Part 2 – EDA driven by an AI agent (Claude Code) |
| `*/reports/` | Auto-EDA HTML reports (ydata-profiling, sweetviz), model result CSVs |
| [part2_agentic_eda/AGENT_SESSION.md](part2_agentic_eda/AGENT_SESSION.md), [AGENT_REPORT.md](part2_agentic_eda/AGENT_REPORT.md) | The prompt, agent trace and the agent's findings |

## Part 1 — what each notebook does
Auto-EDA → manual EDA & visualisation → cleaning → imputation (with a *masked-value benchmark* of imputers) → feature engineering → **clustering** → **anomaly elimination** (3 detectors + voting) → **feature selection** (5 methods + vote) → **AutoML with Auto_ViML** vs hand-built baselines.

### (i) NYC Airbnb — target `log(price)`, random 80/20 split
| Model | R² (log) | RMSE (log) | MAE ($) |
|---|---|---|---|
| HistGradientBoosting (manual) | 0.66 | 0.40 | 51.0 |
| Random Forest (manual) | 0.65 | 0.41 | 51.4 |
| **Auto_ViML (CatBoost)** | 0.62 | 0.42 | 53.4 |
| Ridge | 0.58 | 0.44 | 55.5 |
| Auto_ViML (RandomForest) | 0.56 | 0.45 | 56.0 |
| Median baseline | −0.01 | 0.68 | 80.3 |

Highlights: 11 zero-price rows removed; price skew 19.1 → 0.55 after log; Iterative (MICE) imputer beat KNN / mean / median in the masked-value test; 388 rows (0.8%) removed as anomalies by a 3-detector vote; 45 candidate features → 27 selected. **Auto_ViML was competitive but slightly behind the hand-built gradient booster** (and far slower for the RF back-end).

### (ii) PJM hourly energy (day-ahead forecast, test = 2017-01 → 2018-08)
| Model | MAE (MW) | MAPE % |
|---|---|---|
| LightGBM (manual) | 1,837 | 5.78 |
| **Auto_ViML (CatBoost)** | 1,913 | 6.02 |
| Auto_ViML (RandomForest) | 2,011 | 6.45 |
| Ridge | 1,984 | 6.30 |
| Same hour yesterday | 2,313 | 7.36 |
| Seasonal naive (last week) | 3,482 | 10.92 |

Highlights: file unsorted, 4 DST duplicate timestamps, 30 missing hours → regular grid; seasonal imputation wins for long gaps; day-type clustering of daily load curves; 627 anomalous hours (0.43%) detected on the de-seasonalised residual. **Honest finding:** removing those anomalies did *not* improve forecast accuracy (MAE 1,871 raw vs 1,911 cleaned).

## Part 2 — agentic EDA
Claude Code was given one high-level instruction and drove the whole analysis loop (plan → profile → audit → hypothesise → test → validate → report) on an unseen dataset (Melbourne housing). Output: 13 evidence-backed findings (e.g. missingness is not random; `Landsize==0` is structural for units; CBD distance matters for houses but not units; an impossible `BuildingArea=44,515` that is a copy of `Landsize`). A validation step reported honestly that acting on the findings gave **no meaningful accuracy gain** for gradient boosting. See the agent-vs-manual reflection at the bottom of the notebook.

## Datasets (Kaggle)
- [New York City Airbnb Open Data](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data)
- [Hourly Energy Consumption (PJM)](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption)
- [Melbourne Housing Snapshot](https://www.kaggle.com/datasets/dansbecker/melbourne-housing-snapshot)

## Reproduce
```bash
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install -r requirements.txt
python -m ipykernel install --user --name dm-eda
kaggle datasets download -d dgomonov/new-york-city-airbnb-open-data -p part1_tabular_airbnb/data --unzip
kaggle datasets download -d robikscube/hourly-energy-consumption -p part1_timeseries_energy/data --unzip
kaggle datasets download -d dansbecker/melbourne-housing-snapshot -p part2_agentic_eda/data --unzip
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=dm-eda <notebook>   # run from the notebook's folder
```
Notes: `autoviml 0.2.2` needs `pandas<2.2`, `numpy<2`, `ipython<8.13` (see `requirements.txt`); its XGBoost back-end crashes with current XGBoost, so CatBoost / RandomForest back-ends are used. On macOS keep `MPLBACKEND=Agg` or Auto_ViML's plots block headless runs.
