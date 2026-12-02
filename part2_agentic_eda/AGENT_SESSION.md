# Part 2 — Agent session record (Claude Code)

**Agent:** Claude Code (Anthropic) — an agentic tool that plans, writes code, *executes it*, reads the output and decides the next action.
**Dataset:** Melbourne Housing Snapshot (Kaggle `dansbecker/melbourne-housing-snapshot`), a dataset I had not used in Part 1.

## Instruction given to the agent
> Do a complete exploratory data analysis on `data/melb_data.csv`. Don't just describe columns: audit data quality, form hypotheses, test them statistically, explain missingness, find outliers/impossible values, and tell me what matters for predicting `Price`. Show evidence for every claim, then give me a prioritised cleaning plan.

## What the agent actually did (in order)
| # | Agent action | Tool | Result that changed its next step |
|---|---|---|---|
| 1 | Loaded the file, printed dtypes / missing % / ranges / category counts | python | `BuildingArea` 47% and `YearBuilt` 40% missing; `Landsize` min 0; `YearBuilt` min 1196 → plan a quality audit |
| 2 | Tested *why* the data is missing: Mann-Whitney on price, χ² vs Type / Method / Seller | python | Missingness depends on Type and location (not pure MCAR) → keep rows + flags, impute with models |
| 3 | Hunted impossible values with explicit rules (zeros, >1000 m², year<1800 …) | python | Found `BuildingArea=44,515` = a copy of `Landsize`, `YearBuilt=1196`, `Landsize=433,014` |
| 4 | Noticed `Landsize==0` is 54% for units → asked "error or structural?" | python | Structural (units have no land) → don't impute |
| 5 | Hypothesis tests for drivers: Kruskal-Wallis (Type, Region, Method, Seller), η² for Suburb | python | Suburb alone explains 32% of log-price variance |
| 6 | Per-type correlation of Distance with price | python | **Surprise:** strong for houses (−0.42), ≈0 for units → interaction |
| 7 | Looked at `YearBuilt` by 20-year bucket after seeing weak linear correlation | python | Non-monotonic: heritage homes priciest |
| 8 | Checked whether the "Sold prior" discount is real: OLS raw vs adjusted | python | Shrinks from −0.18 to −0.055 → confounded by property mix |
| 9 | Validated: turned findings into features, 5-fold CV vs naive pipeline | python | **Negative result:** gain within CV noise; KNN imputation hurt. Reported honestly |
| 10 | Generated the findings registry → `AGENT_REPORT.md`, `agent_findings.csv` | python | Final deliverables |

Two things the agent got wrong on its first draft (caught on re-reading the executed output, then corrected): it described `YearBuilt` as "U-shaped" (data show a mild recovery only), and it claimed the cleaning "measurably improved" the model (it did not). The corrected text is in the notebook.

## Deliverables
- `03_agentic_eda_melbourne_housing.ipynb` — executed notebook
- `AGENT_REPORT.md` / `agent_findings.csv` — 13 findings with evidence and recommended action
