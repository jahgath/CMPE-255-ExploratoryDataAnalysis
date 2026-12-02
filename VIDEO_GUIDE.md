# Video guide (record 6 short screen-recordings, ~5–8 min each)

Upload to YouTube (unlisted is fine), then paste links into the table at the top of `README.md`.
Tip: open the executed notebook, scroll as you talk; show 1–2 key output cells per section.

## A. Code walkthrough videos

### 1. Airbnb (tabular)
1. Goal & dataset (why it's "diverse": numeric/categorical/text/date/geo). Task = predict log price.
2. Auto-EDA: open `reports/airbnb_ydata_profile.html` & `airbnb_sweetviz.html`; say what they flagged.
3. Manual EDA: skew + log transform; borough/room-type boxplots; map; **structural missingness heatmap** (reviews_per_month missing ⇔ 0 reviews).
4. Cleaning/imputation: price=0, structural zeros, then the **imputer benchmark** (mask 10% → MICE best).
5. Feature engineering: distance to Midtown, keyword flags, frequency encoding.
6. Clustering: elbow/silhouette, geo clusters map, profile segments; explain why `profile_cluster` isn't used as a feature (leakage).
7. Anomalies: IQR / IsolationForest / LOF → vote ≥2 → 388 rows removed.
8. Feature selection: variance, correlation, MI, Lasso, permutation → consensus. Mention the min-max-scaling fix for variance.
9. AutoML: Auto_ViML call, what it does (feature reduction, RS tuning); results table; say honestly manual HGB is slightly better.

### 2. PJM energy (time series)
1. Goal: day-ahead forecasting; why lags ≥24 (no leakage).
2. Auto-EDA reports. 3. Manual EDA: unsorted file, DST duplicates, gaps; trend, seasonality, heatmaps, STL, ACF, ADF/KPSS.
4. Imputation benchmark by gap length. 5. Anomaly detection on residuals; **show that removal did not help** (final cell).
6. Clustering daily load curves → day-types. 7. Features & selection. 8. Chronological split, baselines vs LightGBM vs Auto_ViML; plots of summer/winter weeks.

### 3. Agentic EDA (Part 2)
1. Show the deck slide on data agents; say you used Claude Code. 2. Show the single prompt (`AGENT_SESSION.md`).
3. Walk the notebook: findings F1–F13 (missingness tests, structural zeros, impossible values, Distance×Type interaction, confounded "SP" discount).
4. Validation step: honest negative result. 5. Reflection table: what the agent did well vs where human judgment was needed.

## B. User-journey videos (the *story* from a user's view)
- **Airbnb:** "I'm a host/analyst who wants a fair nightly price." Journey: raw messy file → what's wrong → cleaned data → price predictor → what drives price (room type, location, availability).
- **Energy:** "I'm a grid planner who needs tomorrow's load." Journey: raw feed w/ gaps → clean hourly series → day-types → forecast vs actual for a hot week and a cold week → how much better than naive (MAE 1.8k vs 3.5k MW).
- **Agentic EDA:** "I'm a analyst with a new dataset and no time." Journey: give one instruction → agent audits, tests hypotheses, flags traps → I read the findings table → I decide what to trust (including the negative result).
