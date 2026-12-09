# Viva Prep Cheat Sheet — Mahnoor (`EDA`, `leakage audit`, `report`)

**Course:** CS808 Tools and Techniques of Data Science
**Project:** Predicting Serious and Fatal Road Collisions from Road, Weather and Time Conditions (UK DfT STATS19, 2024)
**Primary Metric:** `f1_macro` | **Split:** `75,695` train (75.0%) / `25,232` test (25.0%), stratified, `SEED = 808`

---

## Viva Area 1: Your Own Area (`src/eda.py`, `src/leakage_audit.py`)

### Q1. Why did you run all EDA strictly on the training split (`n = 75,695`) instead of the full 100,927 rows?
- Exploring the test split (`25,232` rows) before modeling leaks information about test-set distributions, rare categories, and interaction patterns into feature selection and model family choices.
- Joining via `results/train_ids.csv` keeps the 25% test split untouched as an honest evaluation holdout.

### Q2. Why did you report Cramér's V, Odds Ratios, and Cohen's d alongside p-values?
- At `n = 75,695`, even tiny associations produce `p < 0.001` (every single predictor passes raw, Bonferroni, Holm, and Benjamini-Hochberg thresholds).
- A p-value only indicates whether an effect is unlikely to be zero; **effect sizes** (`Cramér's V`, `Cohen's d` / `Hedges' g`, `OR`, `RR`, `η²`, `ω²`) measure **practical magnitude** and rank which features actually carry signal (`speed_limit` V=0.0975, `road_type` V=0.0962, `pedestrian_crossing` V=0.0947 vs `month` V=0.0295).

### Q3. Why did you pair Welch's t / ANOVA with Mann-Whitney U / Kruskal-Wallis on `speed_limit`?
- `speed_limit` has only 6 discrete values (`20, 30, 40, 50, 60, 70` mph), is right-skewed (`g1 = 1.04`), fails Shapiro-Wilk normality (`W = 0.826` and `0.780`, `p < 1e-4`), and fails Levene's equal-variance test (`F = 343.4`, `p = 1.70e-76`).
- Both parametric (Welch `t = 21.77`, `d = 0.189`; 3-class ANOVA `F = 500.07`, `ω² = 0.0130`) and non-parametric rank tests (Mann-Whitney `Pr(Severe > Slight) = 0.550`, Kruskal-Wallis `H = 893.26`, `p < 1e-100`) agree cleanly.

### Q4. How did you check for data leakage (T3 & T4), and what was your key finding?
- **T4 (44-column audit):** Excluded 27 of 44 raw columns, including **6 direct/post-event leakage features** (`collision_adjusted_severity_slight` r=-0.995, `collision_adjusted_severity_serious` r=+0.954, `enhanced_severity_collision` r=+0.405, `did_police_officer_attend_scene_of_accident` r=-0.198, `collision_injury_based` r=+0.100, `number_of_casualties` r=+0.090). Including `collision_adjusted_severity_slight` alone inflates single-feature test `f1_macro` to `0.9998`.
- **Hidden Proxy Finding:** Retained `special_conditions_at_site == -1` (59,299 rows) overlaps **59,297 / 59,297** with removed leakage column `collision_injury_based == 1` (**raw Cramér's V = 1.0000; cleaned V = 0.9463**). Its `"Unknown"` category captures CRASH-reporting police force differences (28.46% vs 19.69% serious/fatal rate) rather than a physical road hazard.
- **2024 Schema Check:** Verified 4,447 of the 4,500 `junction_detail == 0` rows with real `junction_control` come from `junction_detail_historic` codes 1, 2, 5 (roundabouts/slip roads) moved into `road_type` in the 2024 STATS19 spec.

---

## Viva Area 2: Spark Pipeline (`src/cleaning.py`, `src/preprocessing.py`, `run_all.py`)

- **Before split (`clean()`):** Only stateless, row-wise deterministic constants (dropping 25 columns, mapping sentinel `-1/9/99/3` to null, casting categoricals & filling `"Unknown"`, recoding `junction_control` to `'0'` when `junction_detail == '0'`, extracting `month` and `hour`). Zero cross-row statistics learned.
- **Train/Test Split (`src/split.py`):** Deterministic ID-sorted stratified split in pandas (`SEED = 808`, 75% train / 25% test) saved to `results/train_ids.csv` and `results/test_ids.csv`, then re-joined into Spark using `left_semi` join (avoids non-deterministic Spark `randomSplit` across partitions).
- **Pipeline fit on train only (`build_pipeline()`):** `Imputer` (learns median `30.0` mph), `VectorAssembler`, `StandardScaler` (`withMean=True, withStd=True`, learns train mean `35.899`, std `14.540` vs full `35.881`, `14.535`), `StringIndexer(handleInvalid="keep")`, `OneHotEncoder(handleInvalid="keep")`, final `VectorAssembler` → `151` features (`1` scaled speed + `134` category indicators + `16` unseen slots).
- **Proof in `results/spark_plan.txt`:** The physical plan shows `BroadcastHashJoin ... LeftSemi` against `test_ids.csv` executes **upstream** of the hardcoded `30.0` Imputer expression, proving test rows never influenced fitted parameters.

---

## Viva Area 3: Live Change Predictions (Exam Readiness)

| Examiner's Live Change | Predicted Effect on `f1_macro` & Why |
|---|---|
| **Drop `special_conditions_at_site`** | Slight drop in `f1_macro` (likely ~0.005–0.015) because it removes the CRASH reporting-system proxy (`V = 0.946` with `collision_injury_based`), leaving only genuine physical road/weather/time conditions. |
| **Drop `speed_limit`** | Noticeable drop in `f1_macro` because `speed_limit` has the highest Cramér's V (`0.0975`) and links strongly to rural/urban risk (`V = 0.498`); however, `urban_or_rural_area`, `trunk_road_flag`, and `road_type` partially compensate via collinearity. |
| **Encode `hour` as linear numeric instead of one-hot** | Drop in linear model `f1_macro` because hourly risk is non-linear/U-shaped (lowest at 08:00 ~19%, highest at 00:00–05:00 >28%) and `23:00` and `00:00` are adjacent; tree models are less affected. |
| **Change test share from 0.25 to 0.35** | Point estimate stays very close (dataset is large at 100,927 rows), while the 95% bootstrap CI narrows slightly due to a larger test set (`~35,324` vs `25,232` rows) and slightly smaller training set. |

---

## Viva Area 4: Results Interpretation (`T1`, `T2`, `T6`, `T7`)

- **Why `f1_macro` over Accuracy:** Under 1:3 class imbalance (75.16% Slight vs 24.84% Serious/Fatal), predicting all-Slight gets `0.752` accuracy but `0.429` macro-F1 (zero recall on the positive class).
- **Bootstrap Intervals (T6):** If the 95% bootstrap intervals of the two best models **do not overlap**, the winner is statistically better beyond sampling uncertainty; if they **overlap**, sampling variability cannot rule out equal test performance, so practical simplicity/interpretability should also weigh in.
- **Limitations / What the Data Cannot Tell Us (T7):**
  1. **Single-year (2024) snapshot:** Cannot validate temporal generalization across future years or policy changes.
  2. **Administrative reporting bias (`CRASH` vs non-`CRASH`):** `special_conditions_at_site` Unknowns mirror police-force reporting systems rather than true roadworks/defects.
  3. **Missing exposure & driver factors:** STATS19 collision conditions lack traffic volume (exposure denominator), vehicle speed at impact, seatbelt/helmet use, driver age/impairment, and exact emergency response times.
