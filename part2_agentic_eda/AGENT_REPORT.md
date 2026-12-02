# Agent EDA report — Melbourne Housing

**F1. Price is right-skewed; log(Price) is near-symmetric.**  
*Evidence:* skew 2.24 → 0.18; Q-Q plot nearly linear  
*Action:* model/plot log(Price)

**F2. BuildingArea (47%) / YearBuilt (40%) are NOT missing completely at random: they depend on property Type and (for CouncilArea) strongly on location/price, but effects on price are small for BuildingArea/YearBuilt.**  
*Evidence:* χ² tests vs Type p<0.001; median-price ratio missing/present ≈ 1.02 (BuildingArea), 1.07 (YearBuilt), 1.13 (CouncilArea)  
*Action:* keep rows; impute with model-based imputer + add *_missing indicator flags

**F3. CouncilArea is missing mostly for expensive 'house' sales in specific areas (MAR, location-driven).**  
*Evidence:* Mann-Whitney p≈1e-19; missing share: h 13%, t 6%, u 2%  
*Action:* impute from Suburb/Postcode/lat-long (KNN on coordinates) rather than a global mode

**F4. Landsize==0 is mostly *structural*, not an error: 54% of units have no private land (vs 2% of houses).**  
*Evidence:* Landsize==0 share: h 2%, t 12%, u 54%  
*Action:* keep 0 for units; add has_land flag; do NOT impute them

**F5. Impossible / extreme values exist: YearBuilt=1196 (typo), BuildingArea=44,515 m² (copy of Landsize 44,500), 7 other BuildingArea>1,000, 17 rows with BuildingArea=0, Landsize up to 433,014 m² (Fitzroy house).**  
*Evidence:* see table above  
*Action:* set YearBuilt<1800 and BuildingArea==0/>1000 to NaN then impute; winsorise Landsize at the 99.5th pct (keep log1p)

**F6. Rooms and Bedroom2 are near-duplicates (ρ=0.94); they disagree on only ~5% of rows.**  
*Evidence:* Pearson 0.94  
*Action:* drop Bedroom2 (or use difference as feature)

**F7. Location and type are major price drivers: Southern Metropolitan median $1.25M vs Western Metropolitan $0.79M; houses $1.08M vs units $0.56M.**  
*Evidence:* Kruskal-Wallis p<1e-100 for Type/Region; Suburb alone explains η²=32% of log-price variance  
*Action:* keep Suburb (target/frequency encoded in CV) + Regionname + Type

**F8. Interaction: distance from the CBD matters a lot for houses (ρ=-0.42), weakly for townhouses (-0.14), and essentially not for units (-0.02).**  
*Evidence:* per-type Spearman correlations above  
*Action:* add Distance×Type interaction (or use tree models, which capture it)

**F9. YearBuilt is non-monotonic: pre-1920 heritage homes are the priciest (median $1.3–2.2M), prices bottom out for 1960s builds ($685k) and partially recover for 1980+ ($750–800k) — a rank correlation (-0.37) hides this shape.**  
*Evidence:* median price by 20-year bucket (printed above; note few homes before 1860)  
*Action:* bin YearBuilt or use tree models; add is_heritage (<1920) flag

**F10. BuildingArea is the strongest single numeric predictor (ρ=0.63) but is 47% missing → imputation quality matters most here.**  
*Evidence:* Spearman with logP: BuildingArea 0.63, Rooms 0.54, Bathroom 0.43  
*Action:* KNN/iterative imputation using Rooms, Type, Landsize, Suburb; keep missing flag

**F11. Over the 21 months the market moved only modestly: quarterly medians stay within about ±5% ($860k–$955k). With n=13.6k the Kruskal test is nominally significant (p<0.001), but the effect is small; weekly volume is lumpy because auctions cluster on weekends.**  
*Evidence:* quarterly medians $860k–$955k; Kruskal p=7.4e-08 (significant but small effect)  
*Action:* time is a weak feature here; use a time-based split for validation to stay honest

**F12. The 'sold prior' (SP) discount shrinks after controlling for type/rooms/distance — it is mostly confounding by property mix, not a pure selling-method effect.**  
*Evidence:* OLS coefficient for SP vs S printed above (raw vs adjusted)  
*Action:* keep Method as a feature but do not interpret it causally

**F13. Acting on the findings changes predictive accuracy only marginally for a gradient-boosting model.**  
*Evidence:* naive RMSE 0.1807 vs best (D. + engineered features (F4,F8,F9)) 0.1799 = 0.4% lower, within CV noise — i.e. NOT a meaningful accuracy gain (fold std ≈ 0.0056); worst pipeline: F. D + KNN imputation (F10)  
*Action:* keep the cleaning because it fixes *data correctness* (impossible values) and aids interpretability; do not expect big accuracy gains — HistGradientBoosting already handles NaNs/outliers natively, and KNN imputation did not help
