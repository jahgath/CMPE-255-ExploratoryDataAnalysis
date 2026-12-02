# Video scripts (read aloud) — max 5 minutes each

Three videos, one per notebook. Each combines the **code walkthrough** and the **user journey**.
Each script is ~450 words: ≈3:30–4:00 read straight through, leaving ~1 minute of slack for scrolling and pauses (the timestamps assume that slack). Text in *[brackets]* is what to show on screen — don't read it aloud.
Upload to YouTube (unlisted is fine) and paste the links into the table at the top of `README.md`.
Before recording: open the executed notebook, collapse long Auto_ViML log outputs, and zoom the browser to ~125%.

---

## Video 1 — Part 1(i): NYC Airbnb (tabular)  ·  ~4:30

**[0:00 – title slide / repo README]**
Hi, this is my Part 1 tabular assignment for CMPE 255. I'm using the New York City Airbnb dataset from Kaggle. It has about forty-nine thousand listings and a really diverse mix of data types: numbers, categories, free text, dates and GPS coordinates. The task is to predict the nightly price. I used a coding agent, Claude Code, to write the code, and I'll explain every step.

**[0:30 – the user journey, notebook intro table]**
Let me frame this as a user journey. Imagine I'm an analyst who gets this messy file and has to turn it into a trustworthy price predictor. Step one: understand it. Step two: fix it. Step three: model it.

**[0:50 – Section 1, open the two HTML reports]**
First, auto-EDA. Here are the ydata-profiling and Sweetviz reports. They instantly flag skewed price, missing values in the review columns, and ID columns that carry no meaning. But they can't tell me why, so I dig in manually.

**[1:20 – Section 2 plots]**
Price is extremely skewed, a skew of nineteen. After a log transform it drops to about half a point, so I model log price. The map shows expensive listings clustering around Midtown. And this heatmap is my favourite insight: reviews-per-month is missing exactly when a listing has zero reviews. That's structural missingness, so the right fix is zero, not the mean.

**[1:55 – Section 3, imputer benchmark]**
For cleaning, I removed eleven listings with a price of zero and handled the structural gaps. Then I benchmarked imputers by hiding ten percent of known values. Iterative imputation had the lowest error, ahead of KNN, then mean and median.

**[2:20 – Sections 4–5]**
For feature engineering I added distance to Midtown, keyword flags from the listing titles, and neighbourhood frequency. Then clustering: elbow and silhouette plots choose k. The geo-clusters recover recognisable New York zones, with median prices ranging from about seventy to one hundred seventy-five dollars. I also built listing-profile segments, but I excluded them from the model because price was an input, which would leak the target.

**[3:00 – Section 6]**
For anomalies, I use three detectors: an IQR rule per room type, Isolation Forest, and Local Outlier Factor. A row is removed only if at least two agree. That removed three hundred eighty-eight rows, under one percent.

**[3:25 – Section 7]**
Feature selection uses five methods: variance, correlation, mutual information, Lasso and permutation importance, combined by vote. Forty-five candidates became twenty-seven. Room type, distance to Midtown and availability dominate.

**[3:50 – Section 8, results table]**
Now AutoML with Auto_ViML, using its CatBoost and RandomForest back-ends. The XGBoost back-end crashes in this environment, so I skipped it. Here's the honest result: the hand-built gradient booster is best, with an RMSE of point four zero on log price. Auto_ViML CatBoost is close at point four two, with no manual tuning, and everything beats the median baseline of point six eight.

**[4:20 – conclusions cell]**
So the takeaway for the user: location, room type and availability drive price, and AutoML gets you most of the way with almost no effort, though careful manual work still edged it out. Thanks for watching.

---

## Video 2 — Part 1(ii): PJM hourly energy (time series)  ·  ~4:30

**[0:00 – title slide / README]**
This is my Part 1 time-series assignment. The data is PJM hourly electricity load from Kaggle, I focus on the East region, about a hundred forty-five thousand hourly readings from 2002 to 2018. The task: day-ahead forecasting. To predict the load at hour t, I only use information available at least twenty-four hours earlier, so there's no look-ahead leakage.

**[0:35 – user journey]**
The user here is a grid planner who needs tomorrow's demand. The journey is: a raw feed with gaps, then a clean hourly series, then day-types, then a forecast, and finally how much better it is than a naive guess.

**[0:55 – Sections 1–2]**
Auto-EDA reports first, including ydata-profiling in time-series mode. Then manual checks found real problems: the file isn't sorted, there are four duplicate timestamps, from the clocks falling back, and thirty missing hours. The plots show no strong trend but clear annual, weekly and daily seasonality. The STL decomposition gives a seasonal strength of point six two, and the autocorrelation spikes at twenty-four and one sixty-eight hours, so those lags become key features.

**[1:45 – Section 3, imputation benchmark]**
To repair gaps I benchmarked imputers by hiding gaps of one, three, six and twenty-four hours in known data. Interpolation wins for short gaps, while a seasonal imputer, using the same hour a week earlier, wins for long ones. I apply each where it's best.

**[2:15 – Section 4, anomalies]**
Anomalies in a time series aren't just big numbers. So I remove the typical hour, weekday and month profile first, then flag points with a robust z-score, Isolation Forest and a jump detector. Six hundred twenty-seven hours, point four percent, were flagged by two or more and re-imputed. I'll come back to whether that helped.

**[2:45 – Section 5, clustering]**
Next, clustering. Each day is a twenty-four point curve. KMeans groups days into four day-types, and they separate cleanly by season and by weekday versus weekend. I use yesterday's cluster as a feature, because today's would leak the future.

**[3:15 – Section 6]**
Features: lags, rolling statistics, calendar features with sine and cosine encoding, and US holidays. Five selection methods, combined by vote, keep seventeen of thirty-two.

**[3:40 – Section 7, results table]**
The test set is strictly chronological, January 2017 to August 2018. A seasonal-naive baseline has a mean absolute error of about thirty-five hundred megawatts. Same hour yesterday gets twenty-three hundred. Manual LightGBM is best at eighteen thirty-seven, and Auto_ViML CatBoost is close behind at nineteen thirteen, with no tuning.

**[4:10 – final comparison cell]**
And here's an honest negative result: training on the anomaly-cleaned data did not improve accuracy. Error was eighteen seventy raw versus nineteen eleven cleaned, probably because those peaks are real events. Biggest next step: add weather data. Thanks for watching.

---

## Video 3 — Part 2: Agentic EDA (Melbourne housing)  ·  ~4:30

**[0:00 – title slide / deck slide on data agents]**
For Part 2, the task was to do exploratory analysis using an AI agent instead of doing it by hand. From the course deck's data-agent material I picked Claude Code, which plans, writes code, runs it, reads the output and decides what to do next. I used a dataset I hadn't touched in Part 1: Melbourne housing sales, about thirteen and a half thousand rows.

**[0:40 – show the prompt in the notebook / AGENT_SESSION.md]**
The user journey starts with one instruction: do a complete EDA, audit data quality, form hypotheses and test them statistically, explain missingness, find impossible values, and tell me what matters for price. Show evidence for every claim.

**[1:10 – findings F2 and F3, missingness]**
Here's what the agent did. It noticed building area is forty-seven percent missing and year built forty percent, and instead of just imputing, it asked why. Chi-squared and Mann-Whitney tests showed the missingness depends on property type and location, so it's not random. Its recommendation: keep the rows, add missing-flags, and impute with location-aware models.

**[1:50 – F4 and F5, data quality]**
Then it audited impossible values. It found a house built in the year eleven ninety-six, and a building area of forty-four thousand square metres, which is a copy of the land size next to it. It also checked whether land size of zero was an error, and found fifty-four percent of units have none, so that's structural, not a bug. Don't impute it.

**[2:30 – F7 and F8, hypothesis tests]**
For price drivers, Kruskal-Wallis tests and effect sizes show suburb alone explains thirty-two percent of price variance. The surprise came from splitting by type: distance to the city centre has a correlation of minus point four two for houses, but almost zero for units. That's an interaction a simple model would miss.

**[3:10 – F12, confounding]**
The agent also checked itself. Properties sold prior looked eighteen percent cheaper, but after controlling for type, rooms and distance, the gap shrank to about five percent, so it's mostly confounding, not a real selling-method effect.

**[3:40 – validation table]**
Finally it validated its own advice with cross-validation. This is an honest negative result: acting on the findings changed error only from point one eight one to point one eight zero, within noise, and KNN imputation actually hurt. The cleaning is still worth it for correctness, but don't expect an accuracy jump.

**[4:10 – reflection table]**
My reflection: the agent was fast and rigorous, with the right test for each question, and it reported a negative result. But I still had to judge business relevance, effect sizes versus p-values, and causality. Two of its first-draft claims were wrong, a U-shaped year-built trend and an overstated model gain, and I caught them by reading the executed output. Agents accelerate EDA; they don't replace review. Thanks for watching.
