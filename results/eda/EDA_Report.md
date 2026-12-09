# Exploratory Data Analysis (EDA) Report — CS808 Step-by-Step

**Project:** Predicting Serious and Fatal Road Collisions from Road, Weather and Time Conditions (UK DfT STATS19, 2024)
**Owner:** Mahnoor (`EDA`, `leakage audit`, `report`)
**Scope & Anti-Leakage Discipline:** All EDA statistics, hypothesis tests, PCA, and Factor Analysis were computed **strictly on the training split (`n = 75,695`, 75%)** loaded via `results/train_ids.csv` after applying the deterministic `clean()` rules.

---

## Part 1: Univariate Analysis

### 1.1 Target Distribution & Metric Justification
| level                                   |   binary_target |   train_count |   train_share_pct |
|:----------------------------------------|----------------:|--------------:|------------------:|
| Fatal (1)                               |               1 |          1148 |              1.52 |
| Serious (2)                             |               1 |         17654 |             23.32 |
| Slight (3)                              |               0 |         56893 |             75.16 |
| Combined Positive (Fatal + Serious = 1) |               1 |         18802 |             24.84 |
| Majority Baseline (Always Slight = 0)   |               0 |         56893 |             75.16 |

- **Finding:** Only `1.52%` of crashes are fatal (`1`), while fatal + serious (`serious_or_fatal = 1`) form `24.84%` (`1:3` moderate imbalance). A trivial majority-class baseline (`always 0`) achieves **0.752 accuracy** yet only **0.429 macro-F1** — directly justifying `f1_macro` as the registered primary metric.

### 1.2 Sentinel Missing Codes & Junction Recode Audit
| column                     |   full_unknown_before_recode |   full_unknown_after_recode |   train_unknown_after_recode |   train_unknown_pct |
|:---------------------------|-----------------------------:|----------------------------:|-----------------------------:|--------------------:|
| special_conditions_at_site |                        61971 |                       61971 |                        46463 |               61.38 |
| second_road_class          |                        11167 |                       11167 |                         8388 |               11.08 |
| trunk_road_flag            |                         7080 |                        7080 |                         5269 |                6.96 |
| junction_detail            |                         7007 |                        7007 |                         5233 |                6.91 |
| pedestrian_crossing        |                         4046 |                        4046 |                         2991 |                3.95 |
| weather_conditions         |                         3145 |                        3145 |                         2342 |                3.09 |
| carriageway_hazards        |                         3083 |                        3083 |                         2268 |                3    |
| junction_control           |                        44489 |                        2850 |                         2136 |                2.82 |
| road_type                  |                         2568 |                        2568 |                         1912 |                2.53 |
| road_surface_conditions    |                         2374 |                        2374 |                         1776 |                2.35 |
| light_conditions           |                            6 |                           6 |                            6 |                0.01 |
| speed_limit                |                            3 |                           3 |                            3 |                0    |
| urban_or_rural_area        |                            3 |                           3 |                            2 |                0    |
| day_of_week                |                            0 |                           0 |                            0 |                0    |
| first_road_class           |                            0 |                           0 |                            0 |                0    |

### 1.3 Numerical & Temporal Univariate Statistics
| feature     |   n_valid |   n_missing |   mean |   median |   mode |   min |   q1 |   q3 |   max |   range |   iqr |   sample_var_ddof1 |   sample_std_ddof1 |   skewness_g1 |   kurtosis |   tukey_outliers_1_5_iqr |
|:------------|----------:|------------:|-------:|---------:|-------:|------:|-----:|-----:|------:|--------:|------:|-------------------:|-------------------:|--------------:|-----------:|-------------------------:|
| speed_limit |     75692 |           3 | 35.899 |       30 |     30 |    20 |   30 |   40 |    70 |      50 |    10 |            211.406 |             14.54  |         1.04  |     -0.086 |                    13640 |
| hour        |     75695 |           0 | 13.742 |       15 |     17 |     0 |   10 |   17 |    23 |      23 |     7 |             26.585 |              5.156 |        -0.467 |     -0.205 |                        0 |
| month       |     75695 |           0 |  6.617 |        7 |      6 |     1 |    4 |   10 |    12 |      11 |     6 |             11.666 |              3.416 |        -0.061 |     -1.184 |                        0 |

### 1.4 Categorical Cardinality & Entropy Summary
| feature                    |   cardinality | mode_code   | mode_label              |   mode_share_pct |   unknown_count |   unknown_pct |   rare_levels_lt_1pct |   shannon_entropy_bits |
|:---------------------------|--------------:|:------------|:------------------------|-----------------:|----------------:|--------------:|----------------------:|-----------------------:|
| day_of_week                |             7 | 6           | Friday                  |            16.44 |               0 |          0    |                     0 |                  2.799 |
| first_road_class           |             6 | 3           | A                       |            43.79 |               0 |          0    |                     1 |                  1.796 |
| road_type                  |             6 | 6           | Single carriageway      |            72.88 |            1912 |          2.53 |                     0 |                  1.337 |
| junction_detail            |             7 | 0           | Not at junction         |            45.8  |            5233 |          6.91 |                     0 |                  2.088 |
| junction_control           |             6 | 4           | Give way / uncontrolled |            43.88 |            2136 |          2.82 |                     2 |                  1.623 |
| second_road_class          |             8 | 6           | Unclassified            |            56.27 |            8388 |         11.08 |                     2 |                  1.966 |
| pedestrian_crossing        |             9 | 0           | None within 50m         |            74.17 |            2991 |          3.95 |                     2 |                  1.475 |
| light_conditions           |             6 | 1           | Daylight                |            70.91 |               6 |          0.01 |                     2 |                  1.211 |
| weather_conditions         |             9 | 1           | Fine no high winds      |            78.92 |            2342 |          3.09 |                     4 |                  1.143 |
| road_surface_conditions    |             6 | 1           | Dry                     |            71.2  |            1776 |          2.35 |                     3 |                  1.075 |
| special_conditions_at_site |             9 | Unknown     | Unknown                 |            61.38 |           46463 |         61.38 |                     7 |                  1.045 |
| carriageway_hazards        |            13 | 0           | None                    |            92.78 |            2268 |          3    |                    10 |                  0.573 |
| urban_or_rural_area        |             3 | 1           | Urban                   |            66.59 |               2 |          0    |                     1 |                  0.919 |
| trunk_road_flag            |             3 | 2           | Non-trunk               |            86.63 |            5269 |          6.96 |                     0 |                  0.701 |
| month                      |            12 | 6           | 6                       |             9.1  |               0 |          0    |                     0 |                  3.581 |
| hour                       |            24 | 17          | 17                      |             8.66 |               0 |          0    |                     4 |                  4.287 |

![Univariate Target and Missingness](figures/fig01_univariate_target_and_missingness.png)
![Univariate Numerical Diagnostics](figures/fig02_univariate_numerical_diagnostics.png)

---

## Part 2 & Part 3: Bivariate Analysis, Effect Sizes, Assumptions, Rank Tests & Multiple Comparisons

### 2.1 Categorical vs Target (`chi-square`, `Cramér's V`, Bonferroni / Holm / Benjamini-Hochberg)
| feature                    |   levels |   chi2 |   df |        p_raw |   p_bonferroni |       p_holm |     p_bh_fdr |   cramers_v | cohen_magnitude     | proxy_warning        |
|:---------------------------|---------:|-------:|-----:|-------------:|---------------:|-------------:|-------------:|------------:|:--------------------|:---------------------|
| speed_limit                |        7 | 718.96 |    6 | 4.92322e-152 |   8.36948e-151 | 8.36948e-151 | 8.36948e-151 |      0.0975 | Negligible-to-Small | No                   |
| road_type                  |        6 | 700.59 |    5 | 3.65669e-149 |   6.21638e-148 | 5.85071e-148 | 3.10819e-148 |      0.0962 | Negligible-to-Small | No                   |
| pedestrian_crossing        |        9 | 679.27 |    8 | 2.07098e-141 |   3.52067e-140 | 3.10647e-140 | 1.17356e-140 |      0.0947 | Negligible-to-Small | No                   |
| trunk_road_flag            |        3 | 612.34 |    2 | 1.07589e-133 |   1.82901e-132 | 1.50624e-132 | 4.57252e-133 |      0.0899 | Negligible-to-Small | No                   |
| junction_control           |        6 | 607.87 |    5 | 4.02577e-129 |   6.84381e-128 | 5.2335e-128  | 1.36876e-128 |      0.0896 | Negligible-to-Small | No                   |
| carriageway_hazards        |       13 | 494.09 |   12 | 4.01003e-98  |   6.81706e-97  | 4.01003e-97  | 8.52132e-98  |      0.0808 | Negligible-to-Small | No                   |
| special_conditions_at_site |        9 | 486.07 |    8 | 6.84009e-100 |   1.16282e-98  | 7.5241e-99   | 1.66116e-99  |      0.0801 | Negligible-to-Small | CRASH Proxy Risk     |
| urban_or_rural_area        |        3 | 467.53 |    2 | 3.00567e-102 |   5.10963e-101 | 3.6068e-101  | 8.51606e-102 |      0.0786 | Negligible-to-Small | No                   |
| junction_detail            |        7 | 315.72 |    6 | 3.49537e-65  |   5.94213e-64  | 2.79629e-64  | 5.94213e-65  |      0.0646 | Negligible-to-Small | No                   |
| road_surface_conditions    |        6 | 312.95 |    5 | 1.64748e-65  |   2.80071e-64  | 1.48273e-64  | 3.1119e-65   |      0.0643 | Negligible-to-Small | No                   |
| second_road_class          |        8 | 310.03 |    7 | 4.34839e-63  |   7.39225e-62  | 2.60903e-62  | 6.16021e-63  |      0.064  | Negligible-to-Small | Secondary Confounder |
| light_conditions           |        6 | 303.59 |    5 | 1.69278e-63  |   2.87773e-62  | 1.18495e-62  | 2.61611e-63  |      0.0633 | Negligible-to-Small | No                   |
| hour                       |       24 | 297.1  |   23 | 1.75941e-49  |   2.991e-48    | 7.03765e-49  | 2.13643e-49  |      0.0627 | Negligible-to-Small | No                   |
| weather_conditions         |        9 | 278.8  |    8 | 1.3315e-55   |   2.26355e-54  | 6.65749e-55  | 1.74119e-55  |      0.0607 | Negligible-to-Small | No                   |
| day_of_week                |        7 | 141.2  |    6 | 5.5907e-28   |   9.5042e-27   | 1.67721e-27  | 6.33613e-28  |      0.0432 | Negligible-to-Small | No                   |
| first_road_class           |        6 |  76.16 |    5 | 5.31821e-15  |   9.04096e-14  | 1.06364e-14  | 5.6506e-15   |      0.0317 | Negligible-to-Small | No                   |
| month                      |       12 |  65.92 |   11 | 7.22614e-10  |   1.22844e-08  | 7.22614e-10  | 7.22614e-10  |      0.0295 | Negligible-to-Small | No                   |

- **Why Effect Sizes Matter at `n = 75,695`:** Because sample size is large, every predictor yields `p < 0.001` even after strict Bonferroni/Holm adjustment. **Cramér's V** separates real physical signal (`speed_limit`, `trunk_road_flag`, `urban_or_rural_area`, `junction_control`, `light_conditions`) from weak/noisy columns (`day_of_week`) and surfaces the **`special_conditions_at_site` CRASH reporting proxy**.

### 2.2 Key 2×2 Contrasts: Phi (`φ`), Relative Risk (`RR`), Odds Ratio (`OR`) & 95% CIs
| contrast                                            |   n_total |   exposed_risk_pct |   reference_risk_pct |    phi |   relative_risk_RR |   odds_ratio_OR |   or_ci95_low |   or_ci95_high |      p_value |
|:----------------------------------------------------|----------:|-------------------:|---------------------:|-------:|-------------------:|----------------:|--------------:|---------------:|-------------:|
| High Speed (>=60 mph) vs Urban/Low (<=30 mph)       |     65426 |              32.11 |                22.53 | 0.0905 |              1.425 |           1.626 |         1.56  |          1.695 | 2.01135e-118 |
| Darkness (Unlit/No Lighting: 5,6) vs Daylight (1)   |     58504 |              34.34 |                23.69 | 0.0681 |              1.45  |           1.685 |         1.583 |          1.794 | 5.60782e-61  |
| Rural (2) vs Urban (1)                              |     75693 |              29.63 |                22.44 | 0.0785 |              1.321 |           1.456 |         1.407 |          1.506 | 1.5477e-103  |
| Not at Junction (0) vs At Junction (13,16,17,18,19) |     70462 |              26.93 |                24.11 | 0.0323 |              1.117 |           1.16  |         1.121 |          1.2   | 1.05794e-17  |
| Trunk Road (1) vs Non-Trunk (2)                     |     70426 |              23.3  |                23.81 | 0.0031 |              0.978 |           0.972 |         0.907 |          1.041 | 0.417971     |
| special_conditions Unknown vs Known [CRASH Proxy]   |     75695 |              27.54 |                20.55 | 0.0787 |              1.34  |           1.469 |         1.418 |          1.521 | 6.25451e-104 |

### 2.3 Categorical vs Numerical (`speed_limit`), Assumption Checks & Non-Parametric Rank Tests
| test_scope                                              | parametric_test                   |   parametric_p | parametric_effect             | assumption_check                                              | rank_test                       |       rank_p | rank_effect                                 |
|:--------------------------------------------------------|:----------------------------------|---------------:|:------------------------------|:--------------------------------------------------------------|:--------------------------------|-------------:|:--------------------------------------------|
| speed_limit ~ serious_or_fatal (1 vs 0)                 | Welch t=21.77 (Student t=22.48)   |   3.05972e-104 | Cohen d=0.189, Hedges g=0.189 | Shapiro W=(0.826, 0.780, p<1e-4); Levene F=343.4 (p=1.70e-76) | Mann-Whitney U=588467985        | 4.95282e-109 | Pr(Severe > Slight)=0.550                   |
| speed_limit ~ collision_severity (Fatal/Serious/Slight) | One-way ANOVA F(2, 75689)=500.07  |   1.76303e-216 | eta^2=0.0130, omega^2=0.0130  | Discrete 6-level mph values; Welch/rank test required         | Kruskal-Wallis H=893.26 (df=2)  | 1.07268e-194 | Confirmed across all 3 pairs via Tukey HSD  |
| speed_limit ~ road_type (6 levels)                      | One-way ANOVA F(5, 75686)=2175.98 |   0            | eta^2=0.1257, omega^2=0.1256  | Substantial between-road-type speed differences               | Kruskal-Wallis H=8986.71 (df=5) | 0            | Strong structural link (collinearity check) |

#### Tukey's HSD Post-Hoc Pairwise Comparisons (`speed_limit` across 3 Severity Levels)
| comparison               |   mean_diff_mph |   ci95_low |   ci95_high |   p_adj |
|:-------------------------|----------------:|-----------:|------------:|--------:|
| Fatal (1) - Serious (2)  |           9.753 |      8.722 |      10.784 |       0 |
| Fatal (1) - Slight (3)   |          11.898 |     10.889 |      12.908 |       0 |
| Serious (2) - Slight (3) |           2.145 |      1.854 |       2.437 |       0 |

### 2.4 Numerical vs Numerical Correlations (Pearson `r`, Spearman `ρ`, Kendall `τ`)
| var_1       | var_2       |   pearson_r |   pearson_p |   spearman_rho |   spearman_p |   kendall_tau |   kendall_p |
|:------------|:------------|------------:|------------:|---------------:|-------------:|--------------:|------------:|
| speed_limit | hour        |     -0.0466 | 1.11531e-37 |        -0.0438 |  1.90045e-33 |       -0.0338 | 1.30878e-33 |
| speed_limit | month       |     -0.0003 | 0.929182    |        -0.0012 |  0.748841    |       -0.0009 | 0.752512    |
| speed_limit | day_of_week |     -0.0152 | 2.84902e-05 |        -0.0123 |  0.000733624 |       -0.0098 | 0.000756419 |
| hour        | month       |      0.0072 | 0.047532    |         0.0108 |  0.00299818  |        0.0077 | 0.002807    |
| hour        | day_of_week |      0.0418 | 1.29838e-30 |         0.0384 |  4.77621e-26 |        0.0283 | 2.16843e-26 |
| month       | day_of_week |     -0.0043 | 0.238796    |        -0.0042 |  0.244759    |       -0.003  | 0.263852    |

![Effect Sizes Ranking and OR Forest](figures/fig03_bivariate_effect_sizes_ranking.png)
![Speed Urban and Light Risk](figures/fig04_bivariate_speed_and_road_risk.png)
![Temporal Risk and Volume](figures/fig05_bivariate_temporal_patterns.png)
![Assumptions and Group Comparisons](figures/fig06_assumptions_and_group_comparisons.png)

---

## Part 4: Multivariate Analysis (Redundancy, PCA, Factor Analysis & Interactions)

### 4.1 Top Collinear Feature Pairs (from 17×17 Cramér's V Matrix)
| feature_1                  | feature_2               |   cramers_v |
|:---------------------------|:------------------------|------------:|
| special_conditions_at_site | carriageway_hazards     |    0.526836 |
| trunk_road_flag            | speed_limit             |    0.504556 |
| urban_or_rural_area        | speed_limit             |    0.49821  |
| weather_conditions         | road_surface_conditions |    0.477904 |
| junction_detail            | junction_control        |    0.467725 |
| first_road_class           | trunk_road_flag         |    0.45427  |
| light_conditions           | hour                    |    0.326909 |
| junction_control           | second_road_class       |    0.321435 |

### 4.2 Standardized PCA (12 Domain Indicators) & One-Hot SVD (`134` OHE features → `38` components for 80% variance)
| component   |   eigenvalue |   variance_explained_pct |   cumulative_variance_pct | kaiser_gt_1   |
|:------------|-------------:|-------------------------:|--------------------------:|:--------------|
| PC1         |       2.5646 |                    21.37 |                     21.37 | True          |
| PC2         |       1.8918 |                    15.76 |                     37.14 | True          |
| PC3         |       1.4068 |                    11.72 |                     48.86 | True          |
| PC4         |       1.2555 |                    10.46 |                     59.32 | True          |
| PC5         |       0.9861 |                     8.22 |                     67.54 | False         |
| PC6         |       0.8758 |                     7.3  |                     74.84 | False         |
| PC7         |       0.766  |                     6.38 |                     81.22 | False         |
| PC8         |       0.6406 |                     5.34 |                     86.56 | False         |
| PC9         |       0.5477 |                     4.56 |                     91.12 | False         |
| PC10        |       0.4277 |                     3.56 |                     94.69 | False         |
| PC11        |       0.3571 |                     2.98 |                     97.66 | False         |
| PC12        |       0.2806 |                     2.34 |                    100    | False         |

- **PCA Finding:** 4 components exceed the Kaiser threshold (`λ > 1`), with PC1 capturing `21.37%` and PC1–PC4 capturing `59.32%` of total standardized variance. As seen in `fig08`, the two severity classes overlap heavily in linear PC1–PC2 space, indicating that linear models alone cannot cleanly separate severe crashes without non-linear interactions.

### 4.3 Exploratory Factor Analysis (4 Latent Constructs, Varimax Rotation)
| indicator             |   F1: Rural High-Speed Corridor |   F2: Darkness & Night Hours |   F3: Adverse Weather & Wet Road |   F4: Urban Junction Geometry |   Communality_h2 |   Uniqueness_psi |
|:----------------------|--------------------------------:|-----------------------------:|---------------------------------:|------------------------------:|-----------------:|-----------------:|
| speed_limit           |                           0.871 |                        0.017 |                            0.056 |                        -0.177 |            0.793 |            0.207 |
| is_rural              |                           0.795 |                       -0.007 |                            0.038 |                         0.088 |            0.641 |            0.359 |
| is_dark               |                          -0.02  |                        0.902 |                            0.133 |                        -0.022 |            0.832 |            0.168 |
| is_dark_unlit         |                           0.342 |                        0.449 |                            0.082 |                         0.111 |            0.337 |            0.663 |
| is_wet_or_icy         |                           0.069 |                        0.119 |                            0.859 |                         0.021 |            0.757 |            0.243 |
| is_adverse_weather    |                           0.017 |                        0.078 |                            0.726 |                        -0.031 |            0.535 |            0.465 |
| is_at_junction        |                          -0.288 |                       -0.03  |                           -0.011 |                         0.209 |            0.128 |            0.872 |
| is_trunk_road         |                           0.435 |                        0.01  |                            0.01  |                        -0.475 |            0.415 |            0.585 |
| is_weekend            |                           0.038 |                        0.081 |                           -0.024 |                         0.002 |            0.009 |            0.991 |
| is_night_hour         |                           0.014 |                        0.54  |                            0.011 |                        -0.017 |            0.292 |            0.708 |
| is_single_carriageway |                          -0.083 |                       -0.024 |                            0.009 |                         0.667 |            0.453 |            0.547 |
| has_ped_crossing      |                          -0.344 |                        0.006 |                            0.011 |                        -0.101 |            0.129 |            0.871 |

![17x17 Cramers V Heatmap](figures/fig07_multivariate_cramers_v_heatmap.png)
![PCA and EFA Summary](figures/fig08_multivariate_pca_and_efa.png)
![Multivariate Interactions](figures/fig11_multivariate_interactions.png)

---

## Recommended Report Figures (Checklist Item T5 — Pick 3–4)

Checklist T5 requires *at least three EDA figures in the report, each with the finding it supports*. These four figures are publication-ready for `report.pdf`:

1. **`fig04_bivariate_speed_and_road_risk.png` (Speed Limit, Urban/Rural & Light Risk with 95% Wilson CIs):** Shows serious/fatal risk increases across higher speed limits (20.8% at 20 mph vs 34.9% at 60 mph; Cohen `d = 0.189`) and jumps in rural areas (`OR = 1.46`) and unlit/no-lighting darkness (`OR = 1.69`). Supports retaining `speed_limit` as a scaled continuous feature and keeping `urban_or_rural_area` and `light_conditions`.
2. **`fig05_bivariate_temporal_patterns.png` (Hourly Risk vs Volume, Weekday/Weekend & Monthly Patterns):** Demonstrates that collision volume peaks during daytime commuting hours (08:00, 15:00–17:00), whereas serious/fatal risk peaks sharply overnight (`00:00–05:00`, >28%) and on weekends. This U-shaped/cyclical pattern directly justifies **one-hot encoding `hour` and `month`** in `src/preprocessing.py` rather than treating them linearly.
3. **`fig07_multivariate_cramers_v_heatmap.png` (17×17 Feature Association Matrix):** Reveals strong structural redundancy clusters (`junction_detail`–`junction_control` V = 0.47; `weather_conditions`–`road_surface_conditions` V = 0.48; `speed_limit`–`urban_or_rural_area` V = 0.50). Justifies regularization in linear models and comparing against tree ensembles that handle collinear categorical indicators naturally.
4. **`fig11_multivariate_interactions.png` (Speed × Light Heatmap & Hour × Weekend Interaction Curves):** Shows compounding non-linear risk (e.g., 60 mph unlit roads at 48.0% vs 20 mph daylight at 20.0%) and shifting overnight risk curves between weekdays and weekends. Supports pairing a **tree-ensemble model** alongside a linear model so interaction terms are captured automatically.

---

## How EDA Informed Every Pipeline & Modeling Decision

| EDA Finding | Pipeline / Modeling Decision Supported |
|---|---|
| 1:3 moderate class imbalance (24.8% positive; trivial accuracy 0.752 vs macro-F1 0.429) | Registered `f1_macro` as primary metric; motivates class weighting or threshold tuning in modeling |
| `junction_control` missing (-1) in 90.2% of `junction_detail == 0` rows | Recoded `Unknown` → `'0'` when `junction_detail == '0'` in `src/cleaning.py` |
| `speed_limit` discrete & right-skewed (`g1 = 1.04`, non-normal Q-Q) | Median imputation (`30.0` mph) + `StandardScaler` fitted on train only; rank tests paired with parametric tests |
| Non-linear U-shaped hourly risk & weekend/autumn peaks | One-hot encoded `hour` (24 levels) and `month` (12 levels) instead of linear numeric encoding |
| Heavy linear overlap in PCA + speed×light & hour×weekend interactions | Compare linear model vs non-linear tree ensemble (Spark MLlib + sklearn/XGBoost/MLP alternative) |
| `special_conditions_at_site` Unknown = CRASH reporting proxy (`V = 0.946`) | Flagged in T4 Leakage Audit; run ablation with vs without `special_conditions_at_site` |
