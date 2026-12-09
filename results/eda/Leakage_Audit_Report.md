# Data Leakage Audit Report (T3 & T4)

**Project:** Predicting Serious and Fatal Road Collisions from Road, Weather and Time Conditions (UK DfT STATS19, 2024)
**Owner:** Mahnoor (`EDA`, `leakage audit`, `report`)
**Seed:** `808` | **Full Dataset:** `100,927` rows × `44` raw columns | **Split:** `75,695` train (75.0%) / `25,232` test (25.0%)

---

## Executive Summary (Checklist T3 & T4)

- **T4 Feature Audit Verdict — PASS (with Proxy Advisory):** Out of **44** raw columns, **17** pre-crash road, weather, and time columns (`date`→`month`, `time`→`hour`, `speed_limit`, plus 14 categoricals) are retained; **27** columns are excluded, including **6 direct/post-event leakage columns** whose inclusion would inflate single-feature test `f1_macro` up to `0.9998`.
- **T3 Pipeline & Split Audit Verdict — PASS:** Every assertion passes: disjoint train/test IDs (0 overlap), exact class stratification (`0.2484` positive rate in train, test, and full), deterministic row-wise cleaning only before splitting, and Spark `results/spark_plan.txt` confirms `LeftSemi` join on `test_ids.csv` precedes the train-fitted `Imputer(30.0)` and `StandardScaler`.
- **Critical Proxy-Leakage Discovery:** Even though `collision_injury_based` was removed, retained feature **`special_conditions_at_site`** exhibits **Cramér's V = 1.0000 (raw)** and **V = 0.9463 (cleaned)** with `collision_injury_based`. Its `"Unknown"` category acts as a near-exact administrative proxy for CRASH police reporting rather than a physical road hazard.

---

## 1. Direct & Post-Event Leakage Audit (T4 — All 44 Columns)

### Group Breakdown
| audit_group            |   column_count |
|:-----------------------|---------------:|
| Geographic / Admin     |             10 |
| Historic 2024 Spec     |              4 |
| Identifier / Constant  |              4 |
| Leakage (Post-Event)   |              6 |
| Non-Condition (Choice) |              1 |
| Retained Pre-Crash     |             17 |
| Target / ID            |              2 |

### The 6 Removed Leakage Columns
| column                                      |   nunique | association_type   |   target_association | reason                                                                                                        |
|:--------------------------------------------|----------:|:-------------------|---------------------:|:--------------------------------------------------------------------------------------------------------------|
| number_of_casualties                        |        17 | Pearson r          |               0.0896 | Post-crash casualty count outcome; more casualties mechanically raise the chance of >=1 serious/fatal injury. |
| did_police_officer_attend_scene_of_accident |         3 | Pearson r          |              -0.1979 | Post-crash response outcome; police attend virtually all fatal/serious crashes vs fewer slight crashes.       |
| enhanced_severity_collision                 |         6 | Pearson r          |               0.4046 | Post-event enhanced injury severity sub-classification derived after clinical/police severity coding.         |
| collision_injury_based                      |         2 | Pearson r          |               0.0999 | Post-event CRASH vs non-CRASH injury-based severity reporting flag (tied to severity recording).              |
| collision_adjusted_severity_serious         |     10615 | Pearson r          |               0.954  | DfT post-hoc modelled probability that the collision is Serious; encodes target directly (r ~ +0.954).        |
| collision_adjusted_severity_slight          |     10615 | Pearson r          |              -0.9952 | DfT post-hoc modelled probability that the collision is Slight; encodes target directly (r ~ -0.995).         |

### Single-Feature Test `f1_macro` Impact (Train → Test)
| feature                                     | group                    | type        |   test_f1_macro_dt_depth3 |   test_f1_macro_logreg_balanced |
|:--------------------------------------------|:-------------------------|:------------|--------------------------:|--------------------------------:|
| collision_adjusted_severity_slight          | Leakage (Post-Event)     | numeric     |                    1      |                          0.9998 |
| collision_adjusted_severity_serious         | Leakage (Post-Event)     | numeric     |                    0.9808 |                          0.9782 |
| enhanced_severity_collision                 | Leakage (Post-Event)     | categorical |                    0.8579 |                          0.8752 |
| did_police_officer_attend_scene_of_accident | Leakage (Post-Event)     | categorical |                    0.4291 |                          0.4768 |
| collision_injury_based                      | Leakage (Post-Event)     | categorical |                    0.4291 |                          0.4828 |
| number_of_casualties                        | Leakage (Post-Event)     | numeric     |                    0.4332 |                          0.5283 |
| speed_limit                                 | Retained Pre-Crash       | numeric     |                    0.4291 |                          0.5363 |
| special_conditions_at_site                  | Retained (Proxy Flagged) | categorical |                    0.4291 |                          0.4827 |
| urban_or_rural_area                         | Retained Pre-Crash       | categorical |                    0.4291 |                          0.5332 |
| light_conditions                            | Retained Pre-Crash       | categorical |                    0.4291 |                          0.5171 |

![Leakage vs Retained Comparison](figures/fig09_leakage_audit_comparison.png)

---

## 2. Split & Spark Pipeline Anti-Leakage Verification (T3)

| check                                                       | value                                                                                        | status   |
|:------------------------------------------------------------|:---------------------------------------------------------------------------------------------|:---------|
| Disjoint Train & Test IDs                                   | overlap=0                                                                                    | PASS     |
| Row Conservation                                            | train=75695, test=25232, total=100927                                                        | PASS     |
| Test Share in [0.10, 0.40]                                  | 0.2500                                                                                       | PASS     |
| Stratified Positive Rate Balance                            | overall=0.2484, train=0.2484, test=0.2484, max_diff=0.000012                                 | PASS     |
| Train-Only Imputer Median (speed_limit)                     | train_median=30.0, missing_train=3, missing_test=0                                           | PASS     |
| Train-Only StandardScaler Mean/Std (ddof=1)                 | train=(35.899, 14.540) vs full=(35.881, 14.535)                                              | PASS     |
| Spark Physical Plan: LeftSemi test_ids Before Imputer(30.0) | test_ids_in_plan=True, LeftSemi=True, median_30=True, dag_order_ok=True                      | PASS     |
| Hour Extraction vs Raw 'time' String (Sec 9 #1)             | mismatches=0 / 100927                                                                        | PASS     |
| Unseen Test Categories Scan (Sec 9 #2)                      | total_test_rows_landing_in_unseen_bucket=0                                                   | PASS     |
| 4,500 junction_detail==0 With Real Control (Sec 9 #3)       | rows=4500; historic roundabout/slip (codes 1,2,5)=4447; road_type roundabout/slip (1,7)=2585 | PASS     |

### Unseen Test Categories Check (16 Categorical Columns — Total Test Rows in Unseen Bucket: 0)
| column                     |   train_cardinality |   test_cardinality |   unseen_in_test_count | unseen_categories   |   test_rows_in_unseen_bucket |
|:---------------------------|--------------------:|-------------------:|-----------------------:|:--------------------|-----------------------------:|
| day_of_week                |                   7 |                  7 |                      0 | None                |                            0 |
| first_road_class           |                   6 |                  6 |                      0 | None                |                            0 |
| road_type                  |                   6 |                  6 |                      0 | None                |                            0 |
| junction_detail            |                   7 |                  7 |                      0 | None                |                            0 |
| junction_control           |                   6 |                  6 |                      0 | None                |                            0 |
| second_road_class          |                   8 |                  8 |                      0 | None                |                            0 |
| pedestrian_crossing        |                   9 |                  9 |                      0 | None                |                            0 |
| light_conditions           |                   6 |                  5 |                      0 | None                |                            0 |
| weather_conditions         |                   9 |                  9 |                      0 | None                |                            0 |
| road_surface_conditions    |                   6 |                  6 |                      0 | None                |                            0 |
| special_conditions_at_site |                   9 |                  9 |                      0 | None                |                            0 |
| carriageway_hazards        |                  13 |                 13 |                      0 | None                |                            0 |
| urban_or_rural_area        |                   3 |                  3 |                      0 | None                |                            0 |
| trunk_road_flag            |                   3 |                  3 |                      0 | None                |                            0 |
| month                      |                  12 |                 12 |                      0 | None                |                            0 |
| hour                       |                  24 |                 24 |                      0 | None                |                            0 |

### Verification of the 4,500 `junction_detail == 0` Rows with Real `junction_control`
Cross-tabulating against `road_type` and `junction_detail_historic` confirms these rows stem from the 2024 STATS19 schema update that moved roundabouts/slip-roads out of `junction_detail` into `road_type`:

|   road_type |   junction_detail_historic |   cleaned_junction_control |   row_count |
|------------:|---------------------------:|---------------------------:|------------:|
|           1 |                          1 |                          4 |        1495 |
|           6 |                          1 |                          4 |         669 |
|           1 |                          1 |                          2 |         436 |
|           1 |                          2 |                          4 |         401 |
|           3 |                          5 |                          4 |         278 |
|           6 |                          2 |                          4 |         250 |
|           3 |                          1 |                          4 |         193 |
|           7 |                          5 |                          4 |         105 |
|           3 |                          1 |                          2 |          95 |
|           6 |                          5 |                          4 |          93 |

---

## 3. Hidden Proxy / Indirect Leakage Scan

| feature                    |   V_raw_vs_collision_injury_based |   V_clean_vs_collision_injury_based |   V_clean_vs_enhanced_severity_collision |   V_clean_vs_did_police_officer_attend_scene_of_accident | proxy_flag          |
|:---------------------------|----------------------------------:|------------------------------------:|-----------------------------------------:|---------------------------------------------------------:|:--------------------|
| special_conditions_at_site |                            1      |                              0.9463 |                                   0.4232 |                                                   0.0453 | HIGH PROXY RISK     |
| second_road_class          |                            0.537  |                              0.537  |                                   0.2423 |                                                   0.073  | MODERATE CONFOUNDER |
| speed_limit                |                            0.3405 |                              0.3405 |                                   0.1605 |                                                   0.1897 | MODERATE CONFOUNDER |
| pedestrian_crossing        |                            0.2751 |                              0.2104 |                                   0.0955 |                                                   0.2812 | LOW                 |
| carriageway_hazards        |                            0.1448 |                              0.1074 |                                   0.0514 |                                                   0.2287 | LOW                 |
| first_road_class           |                            0.2271 |                              0.2271 |                                   0.1048 |                                                   0.0772 | LOW                 |
| road_surface_conditions    |                            0.1712 |                              0.1102 |                                   0.0509 |                                                   0.2081 | LOW                 |
| road_type                  |                            0.1917 |                              0.1917 |                                   0.0897 |                                                   0.2037 | LOW                 |
| junction_control           |                            0.2399 |                              0.1974 |                                   0.0915 |                                                   0.1985 | LOW                 |
| weather_conditions         |                            0.1122 |                              0.1122 |                                   0.0524 |                                                   0.169  | LOW                 |
| urban_or_rural_area        |                            0.1639 |                              0.1639 |                                   0.129  |                                                   0.1397 | LOW                 |
| junction_detail            |                            0.1396 |                              0.1396 |                                   0.0685 |                                                   0.127  | LOW                 |
| trunk_road_flag            |                            0.1276 |                              0.1276 |                                   0.1142 |                                                   0.106  | LOW                 |
| light_conditions           |                            0.0686 |                              0.0686 |                                   0.0455 |                                                   0.1074 | LOW                 |
| hour                       |                            0.0374 |                              0.0374 |                                   0.0377 |                                                   0.0775 | LOW                 |
| day_of_week                |                            0.0082 |                              0.0082 |                                   0.0194 |                                                   0.0423 | LOW                 |
| month                      |                            0.0321 |                              0.0321 |                                   0.0204 |                                                   0.0337 | LOW                 |

### Key Findings & Modeling Recommendations
1. **`special_conditions_at_site` (HIGH PROXY RISK, V = 1.0000 raw / 0.9463 cleaned):** 59,297 of the 59,299 `-1` rows are `collision_injury_based == 1` (CRASH reporting). Because CRASH-reporting police forces systematically record higher serious-injury rates (28.46% vs 19.69%), keeping this column embeds police-reporting geography/system artifacts into the model.
2. **`second_road_class` (MODERATE CONFOUNDER, V = 0.5370):** Partially reflects CRASH non-junction coding differences; note carefully in the report.
3. **Recommended Ablation for Modeling & Viva Live-Change (Q3):** Train both MLlib and alternative models with `special_conditions_at_site` included (baseline pipeline) and dropped (clean physical-conditions-only ablation) to measure how much test `f1_macro` relies on this reporting-system proxy.

![Proxy Leakage Special Conditions](figures/fig10_proxy_leakage_special_conditions.png)
