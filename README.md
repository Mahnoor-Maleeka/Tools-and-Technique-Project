# Tools & Technique Project (CS808) — Road Collision Severity Prediction

**Predicting Serious and Fatal Road Collisions from Road, Weather and Time Conditions (UK DfT STATS19, 2024)**

This repository contains the reproducible **Apache Spark** preprocessing pipeline alongside the complete **Step-by-Step Exploratory Data Analysis (CS808 Parts 1–4)** and **Data Leakage Audit (T3 & T4)** for the CS808 Tools and Techniques of Data Science End Semester Project.

---

## Group Ownership (`project.json`)

| Member | Programme | Owned Areas |
|---|---|---|
| **Sahib Dino** | MSDS | Data acquisition, data cleaning & preprocessing, Spark pipeline, feature engineering, `run_all.py` reproducibility |
| **Mahnoor** | MSDS | **Exploratory Data Analysis (EDA)**, **Leakage Audit (T3 & T4)**, **Report** |
| **Kinza Abbasi** | MSDS | MLlib model, MLlib hyperparameter tuning, baseline |
| **Ibrahim Irfan** | MSDS | Alternative model & tuning, evaluation & 95% bootstrap intervals, model comparison, slides |

---

## Project Structure

```text
Tools-and-Technique-Project/
├── project.json                        # Registered problem, group ownership, primary metric (f1_macro)
├── run_all.py                          # End-to-end Spark cleaning, split, and pipeline verification
├── data/
│   └── dft-road-casualty-statistics-collision-2024.csv  # 100,927 rows x 44 columns (18.3 MB)
├── src/
│   ├── cleaning.py                     # Deterministic Spark cleaning & assert_clean()
│   ├── labels.py                       # Binary target: serious_or_fatal = 1 if severity in (1, 2)
│   ├── split.py                        # Stratified ID-sorted split (75,695 train / 25,232 test, seed=808)
│   ├── preprocessing.py                # Train-only Spark ML Pipeline (Imputer, Scaler, StringIndexer, OHE)
│   ├── leakage_audit.py                # T3 & T4 complete 44-column + proxy leakage audit
│   └── eda.py                          # Step-by-step CS808 EDA (Univariate, Bivariate, Effects, Multivariate)
├── notebooks/
│   └── EDA_and_Leakage_Audit.ipynb     # Self-contained runnable notebook: EDA, leakage audit & removal
├── docs/
│   └── Key_notes_cleaning_split_and_preprocessing.docx
└── results/
    ├── train_ids.csv                   # 75,695 deterministic train IDs
    ├── test_ids.csv                    # 25,232 deterministic test IDs
    ├── spark_plan.txt                  # Spark query execution plan proving train-only pipeline fit
    └── eda/
        ├── EDA_Report.md               # Full CS808 EDA report + Top 4 T5 Report Figures
        ├── Leakage_Audit_Report.md     # Full T3 & T4 Leakage Audit + CRASH proxy findings
        ├── Viva_Prep_Cheat_Sheet.md    # 4-area Viva Q&A preparation guide
        ├── tables/                     # 17 structured CSV summary & test tables
        └── figures/                    # 10 publication-quality PNG diagnostic & report figures
```

---

## Quick Start

```bash
# 1. Run the T3 & T4 Data Leakage Audit
python src/leakage_audit.py

# 2. Run the Step-by-Step CS808 EDA (strictly on training split n = 75,695)
python src/eda.py

# 3. Run the Apache Spark cleaning, split, and feature pipeline
python run_all.py
```

---

## Key EDA & Leakage Audit Highlights

- **Strict Anti-Leakage Discipline (T3 & T4):**
  - All EDA statistics, hypothesis tests, PCA, and Factor Analysis run **strictly on `train_ids.csv` (`n = 75,695`)**.
  - **27 of 44 raw columns excluded**, including **6 direct/post-event leakage columns** (`collision_adjusted_severity_slight`, `collision_adjusted_severity_serious`, `enhanced_severity_collision`, `did_police_officer_attend_scene_of_accident`, `collision_injury_based`, `number_of_casualties`). Single-feature test `f1_macro` reaches `0.9998` with `collision_adjusted_severity_slight` vs `0.5363` for the strongest pre-crash feature (`speed_limit`).
  - **Hidden Proxy Leakage Discovery:** Raw `special_conditions_at_site == -1` (59,299 rows) overlaps **59,297 / 59,297** with removed leakage column `collision_injury_based == 1` (`Cramér's V = 1.0000` raw, `0.9463` cleaned), surfacing a CRASH police-reporting artifact.
  - **2024 STATS19 Schema Verification:** Confirmed `4,447` of the `4,500` `junction_detail == 0` rows carrying real `junction_control` were roundabouts/slip roads in `junction_detail_historic` (codes 1, 2, 5) migrated to `road_type` in 2024.
- **Step-by-Step CS808 EDA Findings:**
  - **Part 1 (Univariate):** Moderate 1:3 imbalance (`24.84%` serious/fatal). Trivial majority baseline gets `0.752` accuracy but only `0.429` macro-F1, validating `f1_macro`.
  - **Parts 2 & 3 (Bivariate, Effect Sizes, Assumptions & Rank Tests):** At `n = 75,695`, every feature is statistically significant even after Bonferroni/Holm/BH adjustment; **Cramér's V**, **Odds Ratios**, **Cohen's d**, **Mann-Whitney U (`Pr(Severe > Slight) = 0.550`)**, and **Kruskal-Wallis H (`893.26`)** confirm `speed_limit`, `urban_or_rural_area` (`OR = 1.46`), `light_conditions` (dark unlit/no-lighting `OR = 1.69`), and U-shaped overnight `hour` patterns carry the strongest real signal.
  - **Part 4 (Multivariate):** Standardized PCA (`4` Kaiser components = `59.32%` variance) shows heavy linear class overlap, while Varimax Factor Analysis extracts 4 clean latent constructs (`Rural/Speed`, `Dark/Night`, `Wet/Weather`, `Junction`) and interaction plots (`speed_limit x light_conditions`, `hour x weekend`) demonstrate compounding non-linear risk.

---

## Reports & Artifacts
- [EDA Report (CS808 Parts 1–4)](results/eda/EDA_Report.md)
- [Leakage Audit Report (T3 & T4)](results/eda/Leakage_Audit_Report.md)
- [Viva Prep Cheat Sheet](results/eda/Viva_Prep_Cheat_Sheet.md)
- [Interactive Notebook](notebooks/EDA_and_Leakage_Audit.ipynb)
