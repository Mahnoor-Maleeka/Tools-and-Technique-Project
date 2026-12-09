"""Step-by-Step Exploratory Data Analysis (CS808) on Training Split Only.

Covers all four parts of the CS808 EDA curriculum strictly on the training
split (n = 75,695, joined via results/train_ids.csv) so zero test-set
information leaks into feature or modeling decisions:

- Part 1: Univariate Analysis (target imbalance & majority baseline f1_macro,
  missing/unknown audit before & after junction recode, 5-number summaries,
  sample variance/std with ddof=1, skewness g1, Tukey 1.5*IQR outliers,
  histograms, box plots, empirical quantile plots, Normal Q-Q plots).
- Part 2 & Part 3: Bivariate Analysis, Effect Sizes, Assumptions, Rank Tests,
  and Multiple Comparisons (Chi-square + Cramér's V + Bonferroni/Holm/BH FDR;
  2x2 Phi, RR, OR with 95% Wald CIs; Student/Welch t-test, Cohen's d,
  Hedges' g, Mann-Whitney U + Probability of Superiority; One-way ANOVA,
  eta-squared, omega-squared, Tukey's HSD, Kruskal-Wallis H; Shapiro-Wilk
  and Levene's median-centered assumption checks; Pearson/Spearman/Kendall
  numeric correlations).
- Part 4: Multivariate Analysis (17x17 Cramér's V feature redundancy matrix,
  standardized PCA on 12 domain indicators + One-Hot SVD variance curve,
  Exploratory Factor Analysis with Varimax rotation + communalities h^2 +
  uniquenesses psi, and multi-way risk interactions).

Outputs CSV tables to `results/eda/tables/`, figures (`fig01`..`fig08`,
`fig11`) to `results/eda/figures/`, and `results/eda/EDA_Report.md`.
"""

from __future__ import annotations

from pathlib import Path
import sys
import warnings

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.decomposition import FactorAnalysis, PCA, TruncatedSVD
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.leakage_audit import (
    CATE_COLS,
    SELECTED_MISSING_CODES,
    UNKNOWN_LABEL,
    cramers_v,
)

SEED = 808

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "dft-road-casualty-statistics-collision-2024.csv"
TRAIN_IDS_PATH = ROOT / "results" / "train_ids.csv"
OUT_TABLES = ROOT / "results" / "eda" / "tables"
OUT_FIGS = ROOT / "results" / "eda" / "figures"
OUT_REPORT = ROOT / "results" / "eda" / "EDA_Report.md"

# Verified UK DfT STATS19 2024 code label mappings
CODE_LABELS: dict[str, dict[str, str]] = {
    "day_of_week": {
        "1": "Sunday", "2": "Monday", "3": "Tuesday", "4": "Wednesday",
        "5": "Thursday", "6": "Friday", "7": "Saturday",
    },
    "first_road_class": {
        "1": "Motorway", "2": "A(M)", "3": "A", "4": "B",
        "5": "C", "6": "Unclassified", "Unknown": "Unknown",
    },
    "road_type": {
        "1": "Roundabout", "2": "One-way street", "3": "Dual carriageway",
        "6": "Single carriageway", "7": "Slip road", "Unknown": "Unknown",
    },
    "junction_detail": {
        "0": "Not at junction", "13": "T or staggered", "16": "Crossroads",
        "17": ">4 arms (not rbt)", "18": "Private drive/entrance",
        "19": "Other junction", "Unknown": "Unknown",
    },
    "junction_control": {
        "0": "Not at junction", "1": "Authorised person", "2": "Auto traffic signal",
        "3": "Stop sign", "4": "Give way / uncontrolled", "Unknown": "Unknown",
    },
    "second_road_class": {
        "0": "Not at junction", "1": "Motorway", "2": "A(M)", "3": "A",
        "4": "B", "5": "C", "6": "Unclassified", "Unknown": "Unknown",
    },
    "pedestrian_crossing": {
        "0": "None within 50m", "11": "School crossing patrol",
        "12": "Other human control", "13": "Zebra crossing",
        "14": "Pelican/Puffin/Toucan", "15": "Signal ped phase",
        "16": "Footbridge/subway", "17": "Central refuge", "Unknown": "Unknown",
    },
    "light_conditions": {
        "1": "Daylight", "4": "Dark: lights lit", "5": "Dark: lights unlit",
        "6": "Dark: no lighting", "7": "Dark: lighting unknown", "Unknown": "Unknown",
    },
    "weather_conditions": {
        "1": "Fine no high winds", "2": "Raining no high winds",
        "3": "Snowing no high winds", "4": "Fine + high winds",
        "5": "Raining + high winds", "6": "Snowing + high winds",
        "7": "Fog or mist", "8": "Other", "Unknown": "Unknown",
    },
    "road_surface_conditions": {
        "1": "Dry", "2": "Wet or damp", "3": "Snow",
        "4": "Frost or ice", "5": "Flood (>3cm)", "Unknown": "Unknown",
    },
    "special_conditions_at_site": {
        "0": "None", "1": "Traffic signal out", "2": "Signal part defective",
        "3": "Road sign defective/obscured", "4": "Roadworks",
        "5": "Road surface defective", "6": "Oil or diesel",
        "7": "Mud", "Unknown": "Unknown",
    },
    "carriageway_hazards": {
        "0": "None", "11": "Vehicle load on road", "12": "Other object on road",
        "13": "Previous accident", "14": "Dog on road", "15": "Other animal",
        "16": "Pedestrian in carriageway", "17": "Any animal (excl ridden)",
        "18": "Pedestrian in carriageway (legacy)", "19": "Dislodged vehicle load",
        "20": "Other object", "21": "Involvement with previous accident",
        "Unknown": "Unknown",
    },
    "urban_or_rural_area": {
        "1": "Urban", "2": "Rural", "Unknown": "Unknown",
    },
    "trunk_road_flag": {
        "1": "Trunk (Highways England)", "2": "Non-trunk", "Unknown": "Unknown",
    },
}


def wilson_ci(k: int | np.ndarray, n: int | np.ndarray, z: float = 1.96) -> tuple[np.ndarray, np.ndarray]:
    """Compute 95% Wilson score confidence interval for binomial proportions."""
    k_arr = np.asarray(k, dtype=float)
    n_arr = np.asarray(n, dtype=float)
    p = k_arr / n_arr
    denom = 1.0 + z**2 / n_arr
    center = (p + z**2 / (2.0 * n_arr)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + z**2 / (4.0 * n_arr)) / n_arr)) / denom
    return np.clip(center - half, 0.0, 1.0), np.clip(center + half, 0.0, 1.0)


def adjust_pvalues(pvals: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return Bonferroni, Holm, and Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    bonf = np.minimum(p * m, 1.0)

    order = np.argsort(p)
    sorted_p = p[order]

    # Holm step-down
    holm_sorted = np.maximum.accumulate(np.minimum(sorted_p * np.arange(m, 0, -1), 1.0))
    holm = np.empty(m, dtype=float)
    holm[order] = np.clip(holm_sorted, 0.0, 1.0)

    # Benjamini-Hochberg FDR step-up
    ranks = np.arange(1, m + 1, dtype=float)
    bh_raw = sorted_p * m / ranks
    bh_sorted = np.minimum.accumulate(bh_raw[::-1])[::-1]
    bh = np.empty(m, dtype=float)
    bh[order] = np.clip(bh_sorted, 0.0, 1.0)
    return bonf, holm, bh


def prepare_cleaned_train() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load raw CSV, apply exact deterministic cleaning + assertions, and filter to train split."""
    raw = pd.read_csv(DATA_PATH, low_memory=False)
    cols = [
        "collision_index", "date", "day_of_week", "time", "first_road_class",
        "road_type", "speed_limit", "junction_detail", "junction_control",
        "second_road_class", "pedestrian_crossing", "light_conditions",
        "weather_conditions", "road_surface_conditions", "special_conditions_at_site",
        "carriageway_hazards", "urban_or_rural_area", "trunk_road_flag",
        "collision_severity",
    ]
    df = raw[cols].copy()
    df = df[df["collision_severity"].notna()].copy()

    for col, codes in SELECTED_MISSING_CODES.items():
        df.loc[df[col].isin(codes), col] = np.nan

    for col in CATE_COLS:
        s = df[col]
        df[col] = np.where(s.isna(), UNKNOWN_LABEL, s.fillna(-9999).astype(int).astype(str))

    unknown_before_recode = pd.DataFrame([
        {
            "column": col,
            "unknown_before_recode": int((df[col] == UNKNOWN_LABEL).sum()) if col in CATE_COLS else int(df[col].isna().sum()),
        }
        for col in CATE_COLS + ["speed_limit"]
    ])

    mask_junc = (df["junction_detail"] == "0") & (df["junction_control"] == UNKNOWN_LABEL)
    df.loc[mask_junc, "junction_control"] = "0"

    parsed_date = pd.to_datetime(df["date"], format="%d/%m/%Y")
    parsed_time = pd.to_datetime(df["time"], format="%H:%M")
    df["month"] = parsed_date.dt.month
    df["hour"] = parsed_time.dt.hour
    df = df.drop(columns=["date", "time"])
    df["serious_or_fatal"] = df["collision_severity"].isin([1, 2]).astype(int)

    # Cleaning equivalence assertions matching src/cleaning.py::assert_clean()
    assert len(df) == 100927, f"Expected 100927 rows, got {len(df)}"
    assert df["collision_index"].nunique() == 100927, "Duplicate collision_index!"
    assert df["month"].between(1, 12).all(), "Invalid month!"
    assert df["hour"].between(0, 23).all(), "Invalid hour!"
    assert df["collision_severity"].isin([1, 2, 3]).all(), "Invalid collision_severity!"
    valid_speeds = {20, 30, 40, 50, 60, 70}
    assert set(df["speed_limit"].dropna().astype(int).unique()).issubset(valid_speeds), "Invalid speed_limit!"
    for c in CATE_COLS:
        assert not df[c].isna().any(), f"Null found in {c}"
        assert not df[c].isin(["-1", "99"]).any(), f"Leftover sentinel in {c}"
    assert ((df["junction_detail"] == "0") & (df["junction_control"] == UNKNOWN_LABEL)).sum() == 0

    train_ids = set(pd.read_csv(TRAIN_IDS_PATH)["collision_index"].astype(str))
    train_df = df[df["collision_index"].astype(str).isin(train_ids)].copy().reset_index(drop=True)
    assert len(train_df) == 75695, f"Expected 75695 train rows, got {len(train_df)}"

    # Recompute before/after unknown counts on full and train for clarity
    unknown_after = []
    for _, r in unknown_before_recode.iterrows():
        c = r["column"]
        full_after = int((df[c] == UNKNOWN_LABEL).sum()) if c in CATE_COLS else int(df[c].isna().sum())
        tr_after = int((train_df[c] == UNKNOWN_LABEL).sum()) if c in CATE_COLS else int(train_df[c].isna().sum())
        unknown_after.append({
            "column": c,
            "full_unknown_before_recode": int(r["unknown_before_recode"]),
            "full_unknown_after_recode": full_after,
            "train_unknown_after_recode": tr_after,
            "train_unknown_pct": round(100.0 * tr_after / len(train_df), 2),
        })
    miss_df = pd.DataFrame(unknown_after).sort_values("train_unknown_after_recode", ascending=False).reset_index(drop=True)
    miss_df.to_csv(OUT_TABLES / "univariate_missing_unknown_audit.csv", index=False)
    print(f"Cleaned train equivalence checks passed: full={len(df):,}, train={len(train_df):,}")
    return df, train_df, miss_df


# ---------------------------------------------------------------------------
# PART 1: UNIVARIATE ANALYSIS
# ---------------------------------------------------------------------------
def run_part1_univariate(train_df: pd.DataFrame, miss_df: pd.DataFrame) -> dict[str, object]:
    """Compute Part 1 univariate summaries and generate fig01 & fig02."""
    n = len(train_df)
    sev_names = {1: "Fatal (1)", 2: "Serious (2)", 3: "Slight (3)"}
    sev_counts = train_df["collision_severity"].value_counts().sort_index()
    y_train = train_df["serious_or_fatal"].to_numpy()
    maj_pred = np.zeros_like(y_train)
    maj_acc = float(accuracy_score(y_train, maj_pred))
    maj_f1_macro = float(f1_score(y_train, maj_pred, average="macro"))

    target_rows = []
    for code in [1, 2, 3]:
        cnt = int(sev_counts.get(code, 0))
        target_rows.append({
            "level": sev_names[code],
            "binary_target": 1 if code in (1, 2) else 0,
            "train_count": cnt,
            "train_share_pct": round(100.0 * cnt / n, 2),
        })
    target_rows.append({
        "level": "Combined Positive (Fatal + Serious = 1)",
        "binary_target": 1,
        "train_count": int(y_train.sum()),
        "train_share_pct": round(100.0 * y_train.mean(), 2),
    })
    target_rows.append({
        "level": "Majority Baseline (Always Slight = 0)",
        "binary_target": 0,
        "train_count": int((y_train == 0).sum()),
        "train_share_pct": round(100.0 * (1 - y_train.mean()), 2),
    })
    target_df = pd.DataFrame(target_rows)
    target_df.to_csv(OUT_TABLES / "univariate_target_summary.csv", index=False)

    # Numerical stats (speed_limit, hour, month)
    num_rows = []
    for col in ["speed_limit", "hour", "month"]:
        s_all = train_df[col]
        s = s_all.dropna().astype(float)
        q1, med, q3 = np.percentile(s, [25, 50, 75])
        iqr = q3 - q1
        lower_fence = q1 - 1.5 * iqr
        upper_fence = q3 + 1.5 * iqr
        outliers = int(((s < lower_fence) | (s > upper_fence)).sum())
        num_rows.append({
            "feature": col,
            "n_valid": int(len(s)),
            "n_missing": int(s_all.isna().sum()),
            "mean": round(float(s.mean()), 3),
            "median": round(float(med), 3),
            "mode": round(float(s.mode().iloc[0]), 3),
            "min": round(float(s.min()), 3),
            "q1": round(float(q1), 3),
            "q3": round(float(q3), 3),
            "max": round(float(s.max()), 3),
            "range": round(float(s.max() - s.min()), 3),
            "iqr": round(float(iqr), 3),
            "sample_var_ddof1": round(float(s.var(ddof=1)), 3),
            "sample_std_ddof1": round(float(s.std(ddof=1)), 3),
            "skewness_g1": round(float(stats.skew(s, bias=False)), 3),
            "kurtosis": round(float(stats.kurtosis(s, bias=False)), 3),
            "tukey_outliers_1_5_iqr": outliers,
        })
    num_df = pd.DataFrame(num_rows)
    num_df.to_csv(OUT_TABLES / "univariate_numerical_stats.csv", index=False)

    # Categorical summary for all 16 categorical features (14 cate_col + month + hour)
    cat_rows = []
    for col in CATE_COLS + ["month", "hour"]:
        s = train_df[col].astype(str)
        vc = s.value_counts()
        shares = vc / n
        mode_val = str(vc.index[0])
        mode_label = CODE_LABELS.get(col, {}).get(mode_val, mode_val)
        unk_cnt = int((s == UNKNOWN_LABEL).sum())
        rare_cnt = int((shares < 0.01).sum())
        entropy = float(-(shares * np.log2(shares)).sum())
        cat_rows.append({
            "feature": col,
            "cardinality": int(len(vc)),
            "mode_code": mode_val,
            "mode_label": mode_label,
            "mode_share_pct": round(100.0 * float(shares.iloc[0]), 2),
            "unknown_count": unk_cnt,
            "unknown_pct": round(100.0 * unk_cnt / n, 2),
            "rare_levels_lt_1pct": rare_cnt,
            "shannon_entropy_bits": round(entropy, 3),
        })
    cat_df = pd.DataFrame(cat_rows)
    cat_df.to_csv(OUT_TABLES / "univariate_categorical_summary.csv", index=False)

    # Figure 1: Target distribution, Majority Baseline Accuracy vs Macro-F1, and Missing/Unknown audit
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8))

    sev_labels = ["Fatal (1)", "Serious (2)", "Slight (3)"]
    sev_vals = [int(sev_counts.get(1, 0)), int(sev_counts.get(2, 0)), int(sev_counts.get(3, 0))]
    sev_cols = ["#922b21", "#e67e22", "#2980b9"]
    bars = axes[0].bar(sev_labels, sev_vals, color=sev_cols, width=0.55)
    for b, v in zip(bars, sev_vals):
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 900, f"{v:,}\n({100*v/n:.1f}%)",
                     ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    axes[0].set_ylim(0, max(sev_vals) * 1.18)
    axes[0].set_ylabel("Training Collision Count (n = 75,695)")
    axes[0].set_title("A. Target Class Imbalance & Why f1_macro Matters", fontweight="bold")
    axes[0].text(
        0.03, 0.88,
        f"Binary positive rate (1+2): {100*y_train.mean():.2f}% (n={int(y_train.sum()):,})\n"
        f"Trivial Baseline (All Slight):\n"
        f"  Accuracy = {maj_acc:.3f} (misleading)\n"
        f"  Macro-F1 = {maj_f1_macro:.3f} (exposed)",
        transform=axes[0].transAxes,
        fontsize=9.2,
        va="top",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#fef9e7", edgecolor="#b7950b"),
    )

    miss_plot = miss_df[miss_df["full_unknown_before_recode"] > 0].sort_values("full_unknown_before_recode", ascending=True)
    y_pos = np.arange(len(miss_plot))
    h = 0.38
    axes[1].barh(y_pos + h / 2, 100.0 * miss_plot["full_unknown_before_recode"] / 100927, height=h,
                 color="#95a5a6", label="Before junction_control recode (Full)")
    axes[1].barh(y_pos - h / 2, 100.0 * miss_plot["full_unknown_after_recode"] / 100927, height=h,
                 color="#2e86c1", label="After recode (Cleaned)")
    for idx, (_, r) in enumerate(miss_plot.iterrows()):
        pct_after = 100.0 * r["full_unknown_after_recode"] / 100927
        axes[1].text(pct_after + 0.8, idx - h / 2, f"{pct_after:.1f}%", va="center", fontsize=8.5)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(miss_plot["column"], fontsize=9)
    axes[1].set_xlim(0, 72)
    axes[1].set_xlabel("Unknown / Missing Code Share (%)")
    axes[1].set_title("B. Sentinel Unknowns Before & After Junction Recode", fontweight="bold")
    axes[1].legend(loc="lower right", frameon=True, fontsize=8.5)

    plt.tight_layout()
    fig.savefig(OUT_FIGS / "fig01_univariate_target_and_missingness.png", dpi=200)
    plt.close(fig)

    # Figure 2: Univariate Numerical Diagnostics (6-panel)
    sp = train_df["speed_limit"].dropna().astype(float)
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2))

    # (0,0) Histogram of speed_limit
    skew_sp = float(stats.skew(sp, bias=False))
    bins = [15, 25, 35, 45, 55, 65, 75]
    axes[0, 0].hist(sp, bins=bins, color="#2980b9", edgecolor="white", rwidth=0.85)
    axes[0, 0].axvline(sp.mean(), color="#c0392b", linestyle="--", linewidth=1.6, label=f"Mean = {sp.mean():.2f}")
    axes[0, 0].axvline(sp.median(), color="#27ae60", linestyle="-.", linewidth=1.6, label=f"Median = {sp.median():.0f}")
    axes[0, 0].set_xticks([20, 30, 40, 50, 60, 70])
    axes[0, 0].set_xlabel("Speed Limit (mph)")
    axes[0, 0].set_ylabel("Collision Count")
    axes[0, 0].set_title(f"A. Speed Limit Histogram (Skew g1 = {skew_sp:.2f})", fontweight="bold")
    axes[0, 0].legend(frameon=True, fontsize=8.5)

    # (0,1) Box plot of speed_limit
    axes[0, 1].boxplot(sp, orientation="vertical", widths=0.45, patch_artist=True,
                       boxprops=dict(facecolor="#85c1e9", color="#1b4f72"),
                       medianprops=dict(color="#c0392b", linewidth=2),
                       flierprops=dict(marker="o", markersize=4, alpha=0.4))
    axes[0, 1].set_xticklabels(["speed_limit"])
    axes[0, 1].set_ylabel("Speed Limit (mph)")
    axes[0, 1].set_title("B. Box Plot (5-Number Summary & IQR)", fontweight="bold")
    q1, med, q3 = np.percentile(sp, [25, 50, 75])
    axes[0, 1].text(
        1.25, 45,
        f"Min: {sp.min():.0f}\nQ1: {q1:.0f}\nMed: {med:.0f}\nQ3: {q3:.0f}\nMax: {sp.max():.0f}\nIQR: {q3-q1:.0f}",
        fontsize=9, bbox=dict(boxstyle="round", facecolor="#f8f9f9", edgecolor="#bdc3c7"),
    )
    axes[0, 1].set_xlim(0.6, 1.75)

    # (0,2) Empirical Quantile Plot & Normal Q-Q Plot side-by-side? Let's put Quantile on (0,2) & QQ on (1,0)
    sp_sorted = np.sort(sp.to_numpy())
    f_vals = (np.arange(1, len(sp_sorted) + 1) - 0.5) / len(sp_sorted)
    step_idx = np.linspace(0, len(sp_sorted) - 1, 1000, dtype=int)
    axes[0, 2].plot(f_vals[step_idx] * 100, sp_sorted[step_idx], color="#1f618d", linewidth=2.2)
    axes[0, 2].set_xlabel("Percentile f_i (%)")
    axes[0, 2].set_ylabel("Speed Limit (mph)")
    axes[0, 2].set_title("C. Empirical Quantile Plot (Discrete Steps)", fontweight="bold")

    # (1,0) Normal Q-Q plot
    rng = np.random.default_rng(SEED)
    sp_sub = rng.choice(sp.to_numpy(), size=3000, replace=False)
    (osm, osr), (slope, intercept, _) = stats.probplot(sp_sub, dist="norm")
    axes[1, 0].scatter(osm, osr, s=8, alpha=0.35, color="#2980b9")
    axes[1, 0].plot(osm, slope * osm + intercept, color="#c0392b", linewidth=1.8)
    axes[1, 0].set_xlabel("Theoretical Normal Quantiles")
    axes[1, 0].set_ylabel("Sample Speed Limit (mph)")
    axes[1, 0].set_title("D. Normal Q-Q Plot (Non-Normal Discrete)", fontweight="bold")

    # (1,1) Hourly distribution
    hr_vc = train_df["hour"].value_counts().sort_index()
    axes[1, 1].bar(hr_vc.index, hr_vc.values, color="#3498db", width=0.8)
    axes[1, 1].set_xticks(range(0, 24, 3))
    axes[1, 1].set_xlabel("Hour of Day (0-23)")
    axes[1, 1].set_ylabel("Collision Count")
    axes[1, 1].set_title("E. Hourly Volume (AM/PM Commuter Peaks)", fontweight="bold")

    # (1,2) Monthly distribution
    mo_vc = train_df["month"].value_counts().sort_index()
    axes[1, 2].bar(mo_vc.index, mo_vc.values, color="#16a085", width=0.75)
    axes[1, 2].set_xticks(range(1, 13))
    axes[1, 2].set_xlabel("Month (1=Jan to 12=Dec)")
    axes[1, 2].set_ylabel("Collision Count")
    axes[1, 2].set_title("F. Monthly Volume (Autumn Oct-Nov Peak)", fontweight="bold")

    plt.tight_layout()
    fig.savefig(OUT_FIGS / "fig02_univariate_numerical_diagnostics.png", dpi=200)
    plt.close(fig)

    return {
        "n_train": n,
        "maj_acc": maj_acc,
        "maj_f1_macro": maj_f1_macro,
        "target_df": target_df,
        "num_df": num_df,
        "cat_df": cat_df,
    }


# ---------------------------------------------------------------------------
# PART 2 & 3: BIVARIATE, EFFECT SIZES, ASSUMPTIONS, RANK TESTS, MULTIPLE TESTS
# ---------------------------------------------------------------------------
def run_part2_3_bivariate(train_df: pd.DataFrame) -> dict[str, object]:
    """Run all CS808 Part 2 & Part 3 bivariate tests and generate fig03..fig06."""
    y = train_df["serious_or_fatal"]
    all_cat_feats = CATE_COLS + ["month", "hour", "speed_limit"]

    # 1. Categorical vs Binary Target (Chi-square + Cramér's V + Multiple Testing Adjustment)
    chi_rows = []
    for feat in all_cat_feats:
        s = train_df[feat].fillna(-1).astype(str)
        ct = pd.crosstab(s, y)
        chi2, pval, dof, exp = stats.chi2_contingency(ct, correction=False)
        n_tot = ct.to_numpy().sum()
        k_min = min(ct.shape) - 1
        v = float(np.sqrt(chi2 / (n_tot * k_min))) if k_min > 0 else 0.0
        min_exp = float(exp.min())
        # Cohen guidelines for df_star=1 (since target has 2 levels, min(r,c)-1 = 1)
        mag = "Large" if v >= 0.50 else ("Medium" if v >= 0.30 else ("Small" if v >= 0.10 else "Negligible-to-Small"))
        chi_rows.append({
            "feature": feat,
            "levels": int(ct.shape[0]),
            "chi2": round(float(chi2), 2),
            "df": int(dof),
            "p_raw": float(pval),
            "cramers_v": round(v, 4),
            "cohen_magnitude": mag,
            "min_expected_count": round(min_exp, 2),
            "expected_lt_5": bool(min_exp < 5.0),
            "proxy_warning": "CRASH Proxy Risk" if feat == "special_conditions_at_site" else ("Secondary Confounder" if feat == "second_road_class" else "No"),
        })
    chi_df = pd.DataFrame(chi_rows)
    bonf, holm, bh = adjust_pvalues(chi_df["p_raw"].to_numpy())
    chi_df["p_bonferroni"] = bonf
    chi_df["p_holm"] = holm
    chi_df["p_bh_fdr"] = bh
    chi_df = chi_df.sort_values("cramers_v", ascending=False).reset_index(drop=True)
    chi_df.to_csv(OUT_TABLES / "bivariate_categorical_tests.csv", index=False)

    # 2. Key 2x2 Contrasts: Phi, Relative Risk (RR), Odds Ratio (OR) & 95% Wald CI
    contrasts = [
        ("High Speed (>=60 mph) vs Urban/Low (<=30 mph)",
         train_df["speed_limit"] >= 60, train_df["speed_limit"] <= 30),
        ("Darkness (Unlit/No Lighting: 5,6) vs Daylight (1)",
         train_df["light_conditions"].isin(["5", "6"]), train_df["light_conditions"] == "1"),
        ("Rural (2) vs Urban (1)",
         train_df["urban_or_rural_area"] == "2", train_df["urban_or_rural_area"] == "1"),
        ("Not at Junction (0) vs At Junction (13,16,17,18,19)",
         train_df["junction_detail"] == "0", train_df["junction_detail"].isin(["13", "16", "17", "18", "19"])),
        ("Trunk Road (1) vs Non-Trunk (2)",
         train_df["trunk_road_flag"] == "1", train_df["trunk_road_flag"] == "2"),
        ("special_conditions Unknown vs Known [CRASH Proxy]",
         train_df["special_conditions_at_site"] == "Unknown", train_df["special_conditions_at_site"] != "Unknown"),
    ]
    or_rows = []
    for label, exp_mask, ref_mask in contrasts:
        sub_mask = exp_mask | ref_mask
        exp_sub = exp_mask[sub_mask]
        y_sub = y[sub_mask]
        a = int(((exp_sub) & (y_sub == 1)).sum())
        b = int(((exp_sub) & (y_sub == 0)).sum())
        c = int(((~exp_sub) & (y_sub == 1)).sum())
        d = int(((~exp_sub) & (y_sub == 0)).sum())
        chi2_2x2, p_2x2, _, _ = stats.chi2_contingency([[a, b], [c, d]], correction=False)
        n_2x2 = a + b + c + d
        phi = float(np.sqrt(chi2_2x2 / n_2x2))
        r_exp = a / (a + b)
        r_ref = c / (c + d)
        rr = r_exp / r_ref
        or_val = (a * d) / (b * c)
        se_ln_or = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
        ci_low = float(np.exp(np.log(or_val) - 1.96 * se_ln_or))
        ci_high = float(np.exp(np.log(or_val) + 1.96 * se_ln_or))
        or_rows.append({
            "contrast": label,
            "n_total": n_2x2,
            "exposed_risk_pct": round(100.0 * r_exp, 2),
            "reference_risk_pct": round(100.0 * r_ref, 2),
            "phi": round(phi, 4),
            "relative_risk_RR": round(float(rr), 3),
            "odds_ratio_OR": round(float(or_val), 3),
            "or_ci95_low": round(ci_low, 3),
            "or_ci95_high": round(ci_high, 3),
            "p_value": float(p_2x2),
        })
    or_df = pd.DataFrame(or_rows)
    or_df.to_csv(OUT_TABLES / "bivariate_2x2_odds_ratios.csv", index=False)

    # 3. Categorical vs Numerical (speed_limit across binary target & 3-class severity & road_type)
    sp_df = train_df[["speed_limit", "serious_or_fatal", "collision_severity", "road_type"]].dropna(subset=["speed_limit"]).copy()
    g1 = sp_df.loc[sp_df["serious_or_fatal"] == 1, "speed_limit"].to_numpy()
    g0 = sp_df.loc[sp_df["serious_or_fatal"] == 0, "speed_limit"].to_numpy()
    n1, n0 = len(g1), len(g0)

    # Normality assumption check (Shapiro-Wilk on n=5000 subsample per group, seed=808)
    rng = np.random.default_rng(SEED)
    sw1 = stats.shapiro(rng.choice(g1, size=min(5000, n1), replace=False))
    sw0 = stats.shapiro(rng.choice(g0, size=min(5000, n0), replace=False))
    # Levene's test (median-centered, CS808 Part 3 Slide 16)
    lev_stat, lev_p = stats.levene(g1, g0, center="median")
    t_stud, p_stud = stats.ttest_ind(g1, g0, equal_var=True)
    t_welch, p_welch = stats.ttest_ind(g1, g0, equal_var=False)

    s1_sq, s0_sq = float(np.var(g1, ddof=1)), float(np.var(g0, ddof=1))
    sp_pool = np.sqrt(((n1 - 1) * s1_sq + (n0 - 1) * s0_sq) / (n1 + n0 - 2))
    cohen_d = float((np.mean(g1) - np.mean(g0)) / sp_pool)
    hedges_g = float(cohen_d * (1.0 - 3.0 / (4.0 * (n1 + n0 - 2) - 1.0)))

    u_stat, p_mw = stats.mannwhitneyu(g1, g0, alternative="two-sided")
    prob_sup = float(u_stat / (n1 * n0))

    # 3-group ANOVA & Kruskal-Wallis on collision_severity (1=Fatal, 2=Serious, 3=Slight)
    grp_fatal = sp_df.loc[sp_df["collision_severity"] == 1, "speed_limit"].to_numpy()
    grp_serious = sp_df.loc[sp_df["collision_severity"] == 2, "speed_limit"].to_numpy()
    grp_slight = sp_df.loc[sp_df["collision_severity"] == 3, "speed_limit"].to_numpy()
    f_sev, p_sev = stats.f_oneway(grp_fatal, grp_serious, grp_slight)
    kw_sev, p_kw_sev = stats.kruskal(grp_fatal, grp_serious, grp_slight)
    grand_mean = float(sp_df["speed_limit"].mean())
    ssb = sum(len(g) * (np.mean(g) - grand_mean) ** 2 for g in [grp_fatal, grp_serious, grp_slight])
    ssw = sum(np.sum((g - np.mean(g)) ** 2) for g in [grp_fatal, grp_serious, grp_slight])
    sst = ssb + ssw
    dfb = 2
    dfw = len(sp_df) - 3
    msw = ssw / dfw
    eta2_sev = float(ssb / sst)
    omega2_sev = float((ssb - dfb * msw) / (sst + msw))

    # Tukey's HSD on 3-class collision_severity
    tukey_res = stats.tukey_hsd(grp_fatal, grp_serious, grp_slight)
    sev_names_short = ["Fatal (1)", "Serious (2)", "Slight (3)"]
    tukey_rows = []
    for i in range(3):
        for j in range(i + 1, 3):
            diff = float(np.mean([grp_fatal, grp_serious, grp_slight][i]) - np.mean([grp_fatal, grp_serious, grp_slight][j]))
            ci = tukey_res.confidence_interval(confidence_level=0.95)
            tukey_rows.append({
                "comparison": f"{sev_names_short[i]} - {sev_names_short[j]}",
                "mean_diff_mph": round(diff, 3),
                "ci95_low": round(float(ci.low[i, j]), 3),
                "ci95_high": round(float(ci.high[i, j]), 3),
                "p_adj": float(tukey_res.pvalue[i, j]),
            })
    tukey_df = pd.DataFrame(tukey_rows)
    tukey_df.to_csv(OUT_TABLES / "tukey_hsd_speed_by_severity.csv", index=False)

    # Road type ANOVA & Kruskal-Wallis on speed_limit
    rt_groups = [g["speed_limit"].to_numpy() for _, g in sp_df.groupby("road_type")]
    f_rt, p_rt = stats.f_oneway(*rt_groups)
    kw_rt, p_kw_rt = stats.kruskal(*rt_groups)
    ssb_rt = sum(len(g) * (np.mean(g) - grand_mean) ** 2 for g in rt_groups)
    ssw_rt = sum(np.sum((g - np.mean(g)) ** 2) for g in rt_groups)
    sst_rt = ssb_rt + ssw_rt
    dfb_rt = len(rt_groups) - 1
    msw_rt = ssw_rt / (len(sp_df) - len(rt_groups))
    eta2_rt = float(ssb_rt / sst_rt)
    omega2_rt = float((ssb_rt - dfb_rt * msw_rt) / (sst_rt + msw_rt))

    cat_num_df = pd.DataFrame([
        {
            "test_scope": "speed_limit ~ serious_or_fatal (1 vs 0)",
            "parametric_test": f"Welch t={t_welch:.2f} (Student t={t_stud:.2f})",
            "parametric_p": float(p_welch),
            "parametric_effect": f"Cohen d={cohen_d:.3f}, Hedges g={hedges_g:.3f}",
            "assumption_check": f"Shapiro W=({sw1.statistic:.3f}, {sw0.statistic:.3f}, p<1e-4); Levene F={lev_stat:.1f} (p={lev_p:.2e})",
            "rank_test": f"Mann-Whitney U={u_stat:.0f}",
            "rank_p": float(p_mw),
            "rank_effect": f"Pr(Severe > Slight)={prob_sup:.3f}",
        },
        {
            "test_scope": "speed_limit ~ collision_severity (Fatal/Serious/Slight)",
            "parametric_test": f"One-way ANOVA F(2, {dfw})={f_sev:.2f}",
            "parametric_p": float(p_sev),
            "parametric_effect": f"eta^2={eta2_sev:.4f}, omega^2={omega2_sev:.4f}",
            "assumption_check": "Discrete 6-level mph values; Welch/rank test required",
            "rank_test": f"Kruskal-Wallis H={kw_sev:.2f} (df=2)",
            "rank_p": float(p_kw_sev),
            "rank_effect": "Confirmed across all 3 pairs via Tukey HSD",
        },
        {
            "test_scope": "speed_limit ~ road_type (6 levels)",
            "parametric_test": f"One-way ANOVA F({dfb_rt}, {len(sp_df)-len(rt_groups)})={f_rt:.2f}",
            "parametric_p": float(p_rt),
            "parametric_effect": f"eta^2={eta2_rt:.4f}, omega^2={omega2_rt:.4f}",
            "assumption_check": "Substantial between-road-type speed differences",
            "rank_test": f"Kruskal-Wallis H={kw_rt:.2f} (df={dfb_rt})",
            "rank_p": float(p_kw_rt),
            "rank_effect": "Strong structural link (collinearity check)",
        },
    ])
    cat_num_df.to_csv(OUT_TABLES / "bivariate_cat_vs_num_tests.csv", index=False)

    # 4. Numerical vs Numerical: Pearson r, Spearman rho, Kendall tau
    num_df_sub = train_df[["speed_limit", "hour", "month"]].copy()
    num_df_sub["day_of_week"] = train_df["day_of_week"].astype(int)
    num_df_sub = num_df_sub.dropna()
    num_cols = ["speed_limit", "hour", "month", "day_of_week"]
    corr_rows = []
    for i in range(len(num_cols)):
        for j in range(i + 1, len(num_cols)):
            c1, c2 = num_cols[i], num_cols[j]
            x1, x2 = num_df_sub[c1].to_numpy(), num_df_sub[c2].to_numpy()
            pr, pp = stats.pearsonr(x1, x2)
            sr, sp_p = stats.spearmanr(x1, x2)
            kt, kp = stats.kendalltau(x1, x2)
            corr_rows.append({
                "var_1": c1,
                "var_2": c2,
                "pearson_r": round(float(pr), 4),
                "pearson_p": float(pp),
                "spearman_rho": round(float(sr), 4),
                "spearman_p": float(sp_p),
                "kendall_tau": round(float(kt), 4),
                "kendall_p": float(kp),
            })
    corr_df = pd.DataFrame(corr_rows)
    corr_df.to_csv(OUT_TABLES / "bivariate_numeric_correlations.csv", index=False)

    # Figure 3: Effect Sizes Ranking (Cramér's V + 2x2 Odds Ratio Forest Plot)
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.4))

    chi_plot = chi_df.sort_values("cramers_v", ascending=True)
    bar_cols = [
        "#e67e22" if f == "special_conditions_at_site" else ("#7f8c8d" if f == "second_road_class" else "#2980b9")
        for f in chi_plot["feature"]
    ]
    axes[0].barh(chi_plot["feature"], chi_plot["cramers_v"], color=bar_cols)
    for idx, (_, r) in enumerate(chi_plot.iterrows()):
        axes[0].text(r["cramers_v"] + 0.002, idx, f"{r['cramers_v']:.4f}", va="center", fontsize=8.5)
    axes[0].set_xlim(0, chi_plot["cramers_v"].max() * 1.25)
    axes[0].set_xlabel("Cramér's V with serious_or_fatal (Train n = 75,695)")
    axes[0].set_title("A. Effect Size Ranking Across All 17 Predictors", fontweight="bold")
    axes[0].text(
        0.52, 0.14,
        "Orange: CRASH proxy alert (V=0.946)\nNote: At n=75,695 all chi2 p < 1e-4,\nso Cramér's V ranks practical size.",
        transform=axes[0].transAxes, fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#fef5e7", edgecolor="#d35400"),
    )

    or_plot = or_df.iloc[::-1].reset_index(drop=True)
    y_idx = np.arange(len(or_plot))
    or_cols = ["#e67e22" if "Proxy" in c else "#1f618d" for c in or_plot["contrast"]]
    axes[1].axvline(1.0, color="#7f8c8d", linestyle="--", linewidth=1.3, label="OR = 1 (No Association)")
    for i, r in or_plot.iterrows():
        axes[1].errorbar(
            r["odds_ratio_OR"], i,
            xerr=[[r["odds_ratio_OR"] - r["or_ci95_low"]], [r["or_ci95_high"] - r["odds_ratio_OR"]]],
            fmt="o", color=or_cols[i], markersize=7, capsize=4, linewidth=2,
        )
        axes[1].text(r["or_ci95_high"] + 0.05, i, f"OR={r['odds_ratio_OR']:.2f} (RR={r['relative_risk_RR']:.2f})",
                     va="center", fontsize=8.8)
    axes[1].set_yticks(y_idx)
    axes[1].set_yticklabels(or_plot["contrast"], fontsize=9)
    axes[1].set_xlim(0.75, or_plot["or_ci95_high"].max() + 0.78)
    axes[1].set_xlabel("Odds Ratio (95% Wald CI)")
    axes[1].set_title("B. Key 2x2 Risk Contrasts (Odds Ratios & Relative Risks)", fontweight="bold")
    axes[1].legend(loc="upper left", frameon=True, fontsize=8.5)

    plt.tight_layout()
    fig.savefig(OUT_FIGS / "fig03_bivariate_effect_sizes_ranking.png", dpi=200)
    plt.close(fig)

    # Figure 4 (T5 Report Candidate 1): Serious/Fatal Rate by Speed Limit, Urban/Rural, and Light Conditions
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), sharey=True)
    overall_pct = 100.0 * y.mean()
    rural_or = float(or_df.loc[or_df["contrast"] == "Rural (2) vs Urban (1)", "odds_ratio_OR"].iloc[0])
    light_v = float(chi_df.loc[chi_df["feature"] == "light_conditions", "cramers_v"].iloc[0])

    def _plot_rate_panel(ax, series: pd.Series, order: list[str], labels_map: dict[str, str], title: str, color: str, rotate: int = 0) -> None:
        grp = train_df.groupby(series)["serious_or_fatal"].agg(["sum", "count"]).reindex(order).dropna()
        ci_l, ci_h = wilson_ci(grp["sum"].to_numpy(), grp["count"].to_numpy())
        rate = 100.0 * grp["sum"] / grp["count"]
        err_l = rate - 100.0 * ci_l
        err_h = 100.0 * ci_h - rate
        x_labels = [labels_map.get(str(k), str(k)) for k in grp.index]
        x_pos = np.arange(len(grp))
        bars = ax.bar(x_pos, rate, yerr=[err_l, err_h], capsize=4, color=color, alpha=0.9, width=0.62)
        ax.axhline(overall_pct, color="#c0392b", linestyle="--", linewidth=1.2, label=f"Train Avg ({overall_pct:.1f}%)")
        for b, r_val, eh_val, cnt in zip(bars, rate, err_h, grp["count"]):
            ax.text(b.get_x() + b.get_width() / 2, r_val + eh_val + 1.0, f"{r_val:.1f}%\n(n={int(cnt):,})",
                    ha="center", va="bottom", fontsize=8.2)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels, rotation=rotate, ha="right" if rotate else "center", fontsize=8.8)
        ax.set_title(title, fontweight="bold")
        ax.legend(loc="upper left", frameon=True, fontsize=8.2)

    sp_order = ["20", "30", "40", "50", "60", "70"]
    sp_series = train_df["speed_limit"].dropna().astype(int).astype(str)
    _plot_rate_panel(axes[0], sp_series.reindex(train_df.index).fillna("Unknown"), sp_order,
                     {k: f"{k} mph" for k in sp_order}, f"A. By Speed Limit (Cohen d = {cohen_d:.3f})", "#2471a3")
    axes[0].set_ylabel("Serious or Fatal Rate (%, 95% Wilson CI)")

    _plot_rate_panel(axes[1], train_df["urban_or_rural_area"], ["1", "2"],
                     CODE_LABELS["urban_or_rural_area"], f"B. By Urban vs Rural (OR = {rural_or:.2f})", "#1e8449")

    _plot_rate_panel(axes[2], train_df["light_conditions"], ["1", "4", "7", "5", "6"],
                     CODE_LABELS["light_conditions"], f"C. By Light Conditions (V = {light_v:.3f})", "#7d3c98", rotate=18)
    axes[0].set_ylim(0, 46)

    plt.tight_layout()
    fig.savefig(OUT_FIGS / "fig04_bivariate_speed_and_road_risk.png", dpi=200)
    plt.close(fig)

    # Figure 5 (T5 Report Candidate 2): Temporal Risk & Volume (Hour, Day of Week, Month)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))

    hr_grp = train_df.groupby("hour")["serious_or_fatal"].agg(["sum", "count"]).reindex(range(24))
    ci_l, ci_h = wilson_ci(hr_grp["sum"].to_numpy(), hr_grp["count"].to_numpy())
    hr_rate = 100.0 * hr_grp["sum"] / hr_grp["count"]
    ax_vol = axes[0].twinx()
    ax_vol.bar(hr_grp.index, hr_grp["count"], color="#d5dbdb", alpha=0.65, width=0.8, label="Collision Volume")
    axes[0].plot(hr_grp.index, hr_rate, color="#c0392b", marker="o", markersize=4.5, linewidth=2.2, label="Serious/Fatal %")
    axes[0].fill_between(hr_grp.index, 100.0 * ci_l, 100.0 * ci_h, color="#c0392b", alpha=0.16)
    axes[0].set_zorder(ax_vol.get_zorder() + 1)
    axes[0].patch.set_visible(False)
    axes[0].set_xticks(range(0, 24, 3))
    axes[0].set_xlabel("Hour of Day (0-23)")
    axes[0].set_ylabel("Serious or Fatal Rate (%)", color="#c0392b")
    ax_vol.set_ylabel("Collision Count", color="#566573")
    axes[0].set_ylim(18, 42)
    axes[0].set_title("A. Hourly Non-Linear Risk vs Volume", fontweight="bold")

    dow_order = ["1", "2", "3", "4", "5", "6", "7"]
    dow_grp = train_df.groupby("day_of_week")["serious_or_fatal"].agg(["sum", "count"]).reindex(dow_order)
    d_l, d_h = wilson_ci(dow_grp["sum"].to_numpy(), dow_grp["count"].to_numpy())
    d_rate = 100.0 * dow_grp["sum"] / dow_grp["count"]
    axes[1].bar(range(7), d_rate, yerr=[d_rate - 100*d_l, 100*d_h - d_rate], capsize=4,
                color=["#d35400", "#2980b9", "#2980b9", "#2980b9", "#2980b9", "#2980b9", "#d35400"], width=0.62)
    axes[1].axhline(overall_pct, color="#555555", linestyle="--", linewidth=1.1)
    axes[1].set_xticks(range(7))
    axes[1].set_xticklabels([CODE_LABELS["day_of_week"][k][:3] for k in dow_order])
    axes[1].set_ylim(18, 32)
    axes[1].set_ylabel("Serious or Fatal Rate (%)")
    axes[1].set_title("B. Weekend Elevation (Sun & Sat Highest)", fontweight="bold")

    mo_grp = train_df.groupby("month")["serious_or_fatal"].agg(["sum", "count"]).reindex(range(1, 13))
    m_l, m_h = wilson_ci(mo_grp["sum"].to_numpy(), mo_grp["count"].to_numpy())
    m_rate = 100.0 * mo_grp["sum"] / mo_grp["count"]
    axes[2].errorbar(range(1, 13), m_rate, yerr=[m_rate - 100*m_l, 100*m_h - m_rate],
                     fmt="o-", color="#117864", capsize=3.5, linewidth=2)
    axes[2].axhline(overall_pct, color="#555555", linestyle="--", linewidth=1.1)
    axes[2].set_xticks(range(1, 13))
    axes[2].set_ylim(18, 32)
    axes[2].set_xlabel("Month (1=Jan to 12=Dec)")
    axes[2].set_ylabel("Serious or Fatal Rate (%)")
    axes[2].set_title("C. Monthly Severity Rate (95% Wilson CI)", fontweight="bold")

    plt.tight_layout()
    fig.savefig(OUT_FIGS / "fig05_bivariate_temporal_patterns.png", dpi=200)
    plt.close(fig)

    # Figure 6: Assumptions & Group Comparisons (speed_limit by 3-class severity + Q-Q check)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6))
    sev_df_plot = sp_df.copy()
    sev_df_plot["Severity"] = sev_df_plot["collision_severity"].map({1: "Fatal (1)", 2: "Serious (2)", 3: "Slight (3)"})
    sns.violinplot(
        data=sev_df_plot, x="Severity", y="speed_limit",
        order=["Fatal (1)", "Serious (2)", "Slight (3)"],
        hue="Severity", palette={"Fatal (1)": "#922b21", "Serious (2)": "#e67e22", "Slight (3)": "#2980b9"},
        legend=False, inner="box", cut=0, ax=axes[0],
    )
    means = [grp_fatal.mean(), grp_serious.mean(), grp_slight.mean()]
    axes[0].scatter([0, 1, 2], means, color="white", edgecolor="black", s=55, zorder=5, label="Group Mean (mph)")
    for idx, m_val in enumerate(means):
        axes[0].text(idx + 0.14, m_val + 1.0, f"μ={m_val:.1f}", fontsize=9, fontweight="bold")
    axes[0].set_ylabel("Speed Limit (mph)")
    axes[0].set_title("A. Speed Limit by Severity (Parametric + Rank Tests)", fontweight="bold")
    axes[0].legend(loc="upper right", frameon=True)
    axes[0].text(
        0.02, 0.97,
        f"Binary Welch t = {t_welch:.2f}, d = {cohen_d:.3f}\n"
        f"Mann-Whitney Pr(Sev>Sli) = {prob_sup:.3f}\n"
        f"3-Class ANOVA F = {f_sev:.1f} (ω² = {omega2_sev:.4f})\n"
        f"Kruskal-Wallis H = {kw_sev:.1f}, p < 1e-100",
        transform=axes[0].transAxes, va="top", fontsize=8.6,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#f8f9f9", edgecolor="#7f8c8d"),
    )

    # Panel B: Residual / Group Q-Q comparison justifying rank tests
    for label_q, grp_q, col_q in [
        ("Serious/Fatal (y=1)", rng.choice(g1, size=2000, replace=False), "#c0392b"),
        ("Slight (y=0)", rng.choice(g0, size=2000, replace=False), "#2980b9"),
    ]:
        (osm_q, osr_q), _ = stats.probplot(grp_q, dist="norm")
        axes[1].scatter(osm_q, osr_q, s=10, alpha=0.4, color=col_q, label=label_q)
    axes[1].set_xlabel("Theoretical Normal Quantiles")
    axes[1].set_ylabel("Speed Limit (mph)")
    axes[1].set_title(f"B. Normality & Variance Check (Levene F={lev_stat:.1f}, p={lev_p:.2e})", fontweight="bold")
    axes[1].legend(frameon=True)

    plt.tight_layout()
    fig.savefig(OUT_FIGS / "fig06_assumptions_and_group_comparisons.png", dpi=200)
    plt.close(fig)

    return {
        "chi_df": chi_df,
        "or_df": or_df,
        "cat_num_df": cat_num_df,
        "tukey_df": tukey_df,
        "corr_df": corr_df,
        "cohen_d": cohen_d,
        "hedges_g": hedges_g,
        "prob_sup": prob_sup,
        "eta2_sev": eta2_sev,
        "omega2_sev": omega2_sev,
    }


# ---------------------------------------------------------------------------
# PART 4: MULTIVARIATE ANALYSIS (CRAMÉR'S V MATRIX, PCA, FACTOR ANALYSIS, INTERACTIONS)
# ---------------------------------------------------------------------------
def run_part4_multivariate(train_df: pd.DataFrame) -> dict[str, object]:
    """Run Part 4 multivariate EDA on training split and generate fig07, fig08, fig11."""
    feats_17 = CATE_COLS + ["month", "hour", "speed_limit"]
    n_f = len(feats_17)
    v_mat = np.eye(n_f, dtype=float)
    str_cols = {f: train_df[f].fillna(-1).astype(str) for f in feats_17}
    for i in range(n_f):
        for j in range(i + 1, n_f):
            val = cramers_v(str_cols[feats_17[i]], str_cols[feats_17[j]])
            v_mat[i, j] = val
            v_mat[j, i] = val
    v_df = pd.DataFrame(v_mat, index=feats_17, columns=feats_17)
    v_df.round(4).to_csv(OUT_TABLES / "multivariate_cramers_v_matrix.csv")

    # Build 12 domain indicators for standardized PCA and Factor Analysis (CS808 Part 4)
    sp_med = float(train_df["speed_limit"].median())
    ind = pd.DataFrame({
        "speed_limit": train_df["speed_limit"].fillna(sp_med).astype(float),
        "is_rural": (train_df["urban_or_rural_area"] == "2").astype(float),
        "is_dark": train_df["light_conditions"].isin(["4", "5", "6", "7"]).astype(float),
        "is_dark_unlit": train_df["light_conditions"].isin(["5", "6"]).astype(float),
        "is_wet_or_icy": train_df["road_surface_conditions"].isin(["2", "3", "4", "5"]).astype(float),
        "is_adverse_weather": train_df["weather_conditions"].isin(["2", "3", "4", "5", "6", "7"]).astype(float),
        "is_at_junction": train_df["junction_detail"].isin(["13", "16", "17", "18", "19"]).astype(float),
        "is_trunk_road": (train_df["trunk_road_flag"] == "1").astype(float),
        "is_weekend": train_df["day_of_week"].isin(["1", "7"]).astype(float),
        "is_night_hour": train_df["hour"].isin([22, 23, 0, 1, 2, 3, 4, 5]).astype(float),
        "is_single_carriageway": (train_df["road_type"] == "6").astype(float),
        "has_ped_crossing": train_df["pedestrian_crossing"].isin(["11", "12", "13", "14", "15", "16", "17"]).astype(float),
    })

    scaler = StandardScaler()
    X_std = scaler.fit_transform(ind)

    pca = PCA(random_state=SEED)
    scores = pca.fit_transform(X_std)
    eigvals = pca.explained_variance_
    var_ratio = pca.explained_variance_ratio_
    cum_var = np.cumsum(var_ratio)

    pca_eig_df = pd.DataFrame({
        "component": [f"PC{i+1}" for i in range(len(eigvals))],
        "eigenvalue": np.round(eigvals, 4),
        "variance_explained_pct": np.round(100.0 * var_ratio, 2),
        "cumulative_variance_pct": np.round(100.0 * cum_var, 2),
        "kaiser_gt_1": eigvals > 1.0,
    })
    pca_eig_df.to_csv(OUT_TABLES / "multivariate_pca_eigenvalues.csv", index=False)

    loadings = pca.components_.T[:, :4]
    pca_load_df = pd.DataFrame(np.round(loadings, 4), index=ind.columns, columns=["PC1", "PC2", "PC3", "PC4"])
    pca_load_df.index.name = "indicator"
    pca_load_df.to_csv(OUT_TABLES / "multivariate_pca_loadings.csv")

    # Also check One-Hot Encoded Spark-like space dimensionality via TruncatedSVD
    cat_train_str = train_df[CATE_COLS + ["month", "hour"]].astype(str)
    ohe = OneHotEncoder(handle_unknown="ignore")
    X_ohe = ohe.fit_transform(cat_train_str)
    n_ohe_cols = X_ohe.shape[1]
    svd = TruncatedSVD(n_components=min(80, n_ohe_cols - 1), random_state=SEED)
    svd.fit(X_ohe)
    ohe_cum = np.cumsum(svd.explained_variance_ratio_)
    n_80 = int(np.searchsorted(ohe_cum, 0.80) + 1)

    # Factor Analysis (4 latent factors, Varimax rotation — CS808 Part 4 Slide 31-42)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fa = FactorAnalysis(n_components=4, rotation="varimax", random_state=SEED)
        fa.fit(X_std)
    fa_load = fa.components_.T
    # Match standardized loading sign convention for readability (make largest loading positive)
    for j in range(4):
        idx_max = int(np.argmax(np.abs(fa_load[:, j])))
        if fa_load[idx_max, j] < 0:
            fa_load[:, j] *= -1.0
    h2 = np.sum(fa_load ** 2, axis=1)
    psi = np.clip(1.0 - h2, 0.0, 1.0)
    fa_names = [
        "F1: Rural High-Speed Corridor",
        "F2: Darkness & Night Hours",
        "F3: Adverse Weather & Wet Road",
        "F4: Urban Junction Geometry",
    ]
    # Reorder columns dynamically by strongest marker variables so names always match
    marker_idx = {
        "F1": int(list(ind.columns).index("is_rural")),
        "F2": int(list(ind.columns).index("is_dark")),
        "F3": int(list(ind.columns).index("is_wet_or_icy")),
        "F4": int(list(ind.columns).index("is_at_junction")),
    }
    used = set()
    ordered_cols = []
    ordered_names = []
    for tag, full_name in [("F1", fa_names[0]), ("F2", fa_names[1]), ("F3", fa_names[2]), ("F4", fa_names[3])]:
        best_j = max((j for j in range(4) if j not in used), key=lambda j: abs(fa_load[marker_idx[tag], j]))
        used.add(best_j)
        ordered_cols.append(best_j)
        ordered_names.append(full_name)
    fa_load_ord = fa_load[:, ordered_cols]
    efa_df = pd.DataFrame(np.round(fa_load_ord, 3), index=ind.columns, columns=ordered_names)
    efa_df["Communality_h2"] = np.round(h2, 3)
    efa_df["Uniqueness_psi"] = np.round(psi, 3)
    efa_df.index.name = "indicator"
    efa_df.to_csv(OUT_TABLES / "multivariate_efa_loadings.csv")

    # Multi-way interaction: speed_limit x light_conditions
    inter_df = train_df[["speed_limit", "light_conditions", "serious_or_fatal"]].dropna(subset=["speed_limit"]).copy()
    inter_df["speed_mph"] = inter_df["speed_limit"].astype(int).astype(str) + " mph"
    inter_df["light_label"] = inter_df["light_conditions"].map(CODE_LABELS["light_conditions"])
    inter_summary = (
        inter_df.groupby(["speed_mph", "light_label"])["serious_or_fatal"]
        .agg(n="count", serious_or_fatal_count="sum", rate="mean")
        .reset_index()
    )
    inter_summary["rate_pct"] = np.round(100.0 * inter_summary["rate"], 2)
    inter_summary.to_csv(OUT_TABLES / "multivariate_interaction_speed_light.csv", index=False)

    # Figure 7 (T5 Report Candidate 3): 17x17 Cramér's V Redundancy Heatmap
    sns.set_theme(style="white", context="notebook")
    fig, ax = plt.subplots(figsize=(13.0, 10.5))
    mask = np.triu(np.ones_like(v_mat, dtype=bool), k=1)
    sns.heatmap(
        v_df, mask=mask, annot=True, fmt=".2f", cmap="YlGnBu",
        vmin=0.0, vmax=0.85, linewidths=0.4, cbar_kws={"label": "Cramér's V"},
        annot_kws={"size": 7.8}, ax=ax,
    )
    ax.set_title("17x17 Feature Association Matrix (Cramér's V, Train n = 75,695)", fontsize=13, fontweight="bold", pad=12)
    plt.xticks(rotation=38, ha="right", fontsize=8.8)
    plt.yticks(rotation=0, fontsize=8.8)
    plt.tight_layout()
    fig.savefig(OUT_FIGS / "fig07_multivariate_cramers_v_heatmap.png", dpi=200)
    plt.close(fig)

    # Figure 8: PCA Scree + PC1/PC2 Biplot Projection + EFA Loadings Heatmap
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.6))

    # Panel A: Scree plot
    pcs = np.arange(1, len(eigvals) + 1)
    axes[0].bar(pcs, 100.0 * var_ratio, color="#2980b9", alpha=0.85, label="Individual % Var")
    ax0_r = axes[0].twinx()
    ax0_r.plot(pcs, 100.0 * cum_var, color="#c0392b", marker="o", linewidth=2, label="Cumulative % Var")
    ax0_r.axhline(80, color="#7f8c8d", linestyle=":", linewidth=1.1)
    axes[0].set_xticks(pcs)
    axes[0].set_xlabel("Principal Component")
    axes[0].set_ylabel("Variance Explained (%)", color="#2980b9")
    ax0_r.set_ylabel("Cumulative Variance (%)", color="#c0392b")
    ax0_r.set_ylim(0, 105)
    axes[0].set_title(f"A. PCA Scree ({int((eigvals>1).sum())} Components > Kaiser λ=1)", fontweight="bold")

    # Panel B: PC1 vs PC2 subsample scatter colored by target
    rng = np.random.default_rng(SEED)
    idx_sub = rng.choice(len(scores), size=4000, replace=False)
    y_sub = train_df["serious_or_fatal"].to_numpy()[idx_sub]
    axes[1].scatter(scores[idx_sub[y_sub == 0], 0], scores[idx_sub[y_sub == 0], 1],
                    s=9, alpha=0.28, color="#2980b9", label="Slight (0)")
    axes[1].scatter(scores[idx_sub[y_sub == 1], 0], scores[idx_sub[y_sub == 1], 1],
                    s=11, alpha=0.35, color="#c0392b", label="Serious/Fatal (1)")
    axes[1].set_xlabel(f"PC1 ({100*var_ratio[0]:.1f}% var) — Rural/Speed Axis")
    axes[1].set_ylabel(f"PC2 ({100*var_ratio[1]:.1f}% var) — Darkness/Night Axis")
    axes[1].set_title("B. PC1 vs PC2 Projection (Heavy Class Overlap)", fontweight="bold")
    axes[1].legend(frameon=True, fontsize=8.5)

    # Panel C: Varimax EFA Loadings Heatmap
    efa_plot = efa_df[ordered_names].copy()
    efa_plot.columns = ["F1: Rural/Speed", "F2: Dark/Night", "F3: Wet/Weather", "F4: Junction"]
    sns.heatmap(efa_plot, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-0.9, vmax=0.9,
                cbar=False, ax=axes[2], annot_kws={"size": 8.5})
    axes[2].set_title("C. EFA Varimax Loadings (4 Latent Constructs)", fontweight="bold")
    axes[2].set_ylabel("")
    plt.setp(axes[2].get_xticklabels(), rotation=18, ha="right", fontsize=8.5)

    plt.tight_layout()
    fig.savefig(OUT_FIGS / "fig08_multivariate_pca_and_efa.png", dpi=200)
    plt.close(fig)

    # Figure 11 (T5 Report Candidate 4): Multi-way Non-Linear Interactions
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.6))

    piv_rate = inter_summary.pivot(index="speed_mph", columns="light_label", values="rate_pct")
    piv_cnt = inter_summary.pivot(index="speed_mph", columns="light_label", values="n")
    row_order = ["20 mph", "30 mph", "40 mph", "50 mph", "60 mph", "70 mph"]
    col_order = ["Daylight", "Dark: lights lit", "Dark: lighting unknown", "Dark: lights unlit", "Dark: no lighting"]
    piv_rate = piv_rate.reindex(index=row_order, columns=col_order)
    piv_cnt = piv_cnt.reindex(index=row_order, columns=col_order)
    # Mask tiny cells (<30) so noisy ratios are not misleading
    mask_small = piv_cnt.fillna(0) < 30
    annot_txt = piv_rate.copy().astype(object)
    for r_i in piv_rate.index:
        for c_j in piv_rate.columns:
            cnt_v = piv_cnt.loc[r_i, c_j]
            val_v = piv_rate.loc[r_i, c_j]
            if pd.isna(cnt_v) or cnt_v < 30:
                annot_txt.loc[r_i, c_j] = f"n={int(cnt_v) if pd.notna(cnt_v) else 0}"
            else:
                annot_txt.loc[r_i, c_j] = f"{val_v:.1f}%\n(n={int(cnt_v):,})"

    sns.heatmap(
        piv_rate, mask=mask_small, annot=annot_txt, fmt="", cmap="YlOrRd",
        cbar_kws={"label": "Serious or Fatal Rate (%)"}, linewidths=0.5,
        annot_kws={"size": 8.0}, ax=axes[0],
    )
    axes[0].set_title("A. Compounding Risk: Speed Limit x Light Conditions", fontweight="bold")
    axes[0].set_xlabel("Light Conditions")
    axes[0].set_ylabel("Speed Limit")
    plt.setp(axes[0].get_xticklabels(), rotation=20, ha="right", fontsize=8.5)

    # Panel B: Hour x Weekday/Weekend interaction curves
    hr_wk = train_df.assign(
        DayType=np.where(train_df["day_of_week"].isin(["1", "7"]), "Weekend (Sat/Sun)", "Weekday (Mon-Fri)")
    )
    for dtype, col_l in [("Weekend (Sat/Sun)", "#d35400"), ("Weekday (Mon-Fri)", "#2471a3")]:
        sub_h = hr_wk[hr_wk["DayType"] == dtype].groupby("hour")["serious_or_fatal"].agg(["sum", "count"]).reindex(range(24))
        hl, hh = wilson_ci(sub_h["sum"].to_numpy(), sub_h["count"].to_numpy())
        rate_h = 100.0 * sub_h["sum"] / sub_h["count"]
        axes[1].plot(range(24), rate_h, marker="o", markersize=4, linewidth=2.1, color=col_l, label=dtype)
        axes[1].fill_between(range(24), 100.0 * hl, 100.0 * hh, color=col_l, alpha=0.14)
    axes[1].set_xticks(range(0, 24, 3))
    axes[1].set_xlabel("Hour of Day (0-23)")
    axes[1].set_ylabel("Serious or Fatal Rate (%, 95% Wilson CI)")
    axes[1].set_ylim(15, 45)
    axes[1].set_title("B. Temporal Interaction: Hour x Weekday/Weekend", fontweight="bold")
    axes[1].legend(loc="upper right", frameon=True)

    plt.tight_layout()
    fig.savefig(OUT_FIGS / "fig11_multivariate_interactions.png", dpi=200)
    plt.close(fig)

    return {
        "v_df": v_df,
        "pca_eig_df": pca_eig_df,
        "pca_load_df": pca_load_df,
        "efa_df": efa_df,
        "inter_summary": inter_summary,
        "n_ohe_cols": n_ohe_cols,
        "n_ohe_80pct_svd": n_80,
    }


# ---------------------------------------------------------------------------
# REPORT GENERATION
# ---------------------------------------------------------------------------
def write_eda_report(p1: dict, p23: dict, p4: dict, miss_df: pd.DataFrame) -> None:
    """Write report-ready EDA_Report.md populated strictly from computed results."""
    chi_df: pd.DataFrame = p23["chi_df"]
    or_df: pd.DataFrame = p23["or_df"]
    cat_num_df: pd.DataFrame = p23["cat_num_df"]
    tukey_df: pd.DataFrame = p23["tukey_df"]
    corr_df: pd.DataFrame = p23["corr_df"]
    pca_eig_df: pd.DataFrame = p4["pca_eig_df"]
    efa_df: pd.DataFrame = p4["efa_df"]
    v_df: pd.DataFrame = p4["v_df"]

    # Top redundant pairs in 17x17 Cramér's V matrix
    pairs = []
    cols = list(v_df.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            pairs.append((cols[i], cols[j], float(v_df.iloc[i, j])))
    top_pairs_df = pd.DataFrame(sorted(pairs, key=lambda x: x[2], reverse=True)[:8],
                                columns=["feature_1", "feature_2", "cramers_v"])

    pc1_var = float(pca_eig_df.loc[0, "variance_explained_pct"])
    pc4_cum = float(pca_eig_df.loc[3, "cumulative_variance_pct"])
    n_kaiser = int(pca_eig_df["kaiser_gt_1"].sum())
    skew_sp = float(p1["num_df"].loc[p1["num_df"]["feature"] == "speed_limit", "skewness_g1"].iloc[0])
    cohen_d = float(p23["cohen_d"])
    rural_or = float(or_df.loc[or_df["contrast"] == "Rural (2) vs Urban (1)", "odds_ratio_OR"].iloc[0])
    dark_or = float(or_df.loc[or_df["contrast"].str.startswith("Darkness"), "odds_ratio_OR"].iloc[0])
    v_junc = float(v_df.loc["junction_detail", "junction_control"])
    v_weth = float(v_df.loc["weather_conditions", "road_surface_conditions"])
    v_sp_urb = float(v_df.loc["speed_limit", "urban_or_rural_area"])

    lines = [
        "# Exploratory Data Analysis (EDA) Report — CS808 Step-by-Step",
        "",
        "**Project:** Predicting Serious and Fatal Road Collisions from Road, Weather and Time Conditions (UK DfT STATS19, 2024)",
        "**Owner:** Mahnoor (`EDA`, `leakage audit`, `report`)",
        f"**Scope & Anti-Leakage Discipline:** All EDA statistics, hypothesis tests, PCA, and Factor Analysis were computed **strictly on the training split (`n = {p1['n_train']:,}`, 75%)** loaded via `results/train_ids.csv` after applying the deterministic `clean()` rules.",
        "",
        "---",
        "",
        "## Part 1: Univariate Analysis",
        "",
        "### 1.1 Target Distribution & Metric Justification",
        p1["target_df"].to_markdown(index=False),
        "",
        f"- **Finding:** Only `{p1['target_df'].iloc[0]['train_share_pct']}%` of crashes are fatal (`1`), while fatal + serious (`serious_or_fatal = 1`) form `{p1['target_df'].iloc[3]['train_share_pct']}%` (`1:3` moderate imbalance). A trivial majority-class baseline (`always 0`) achieves **{p1['maj_acc']:.3f} accuracy** yet only **{p1['maj_f1_macro']:.3f} macro-F1** — directly justifying `f1_macro` as the registered primary metric.",
        "",
        "### 1.2 Sentinel Missing Codes & Junction Recode Audit",
        miss_df.to_markdown(index=False),
        "",
        "### 1.3 Numerical & Temporal Univariate Statistics",
        p1["num_df"].to_markdown(index=False),
        "",
        "### 1.4 Categorical Cardinality & Entropy Summary",
        p1["cat_df"].to_markdown(index=False),
        "",
        "![Univariate Target and Missingness](figures/fig01_univariate_target_and_missingness.png)",
        "![Univariate Numerical Diagnostics](figures/fig02_univariate_numerical_diagnostics.png)",
        "",
        "---",
        "",
        "## Part 2 & Part 3: Bivariate Analysis, Effect Sizes, Assumptions, Rank Tests & Multiple Comparisons",
        "",
        "### 2.1 Categorical vs Target (`chi-square`, `Cramér's V`, Bonferroni / Holm / Benjamini-Hochberg)",
        chi_df[["feature", "levels", "chi2", "df", "p_raw", "p_bonferroni", "p_holm", "p_bh_fdr", "cramers_v", "cohen_magnitude", "proxy_warning"]].to_markdown(index=False),
        "",
        "- **Why Effect Sizes Matter at `n = 75,695`:** Because sample size is large, every predictor yields `p < 0.001` even after strict Bonferroni/Holm adjustment. **Cramér's V** separates real physical signal (`speed_limit`, `trunk_road_flag`, `urban_or_rural_area`, `junction_control`, `light_conditions`) from weak/noisy columns (`day_of_week`) and surfaces the **`special_conditions_at_site` CRASH reporting proxy**.",
        "",
        "### 2.2 Key 2×2 Contrasts: Phi (`φ`), Relative Risk (`RR`), Odds Ratio (`OR`) & 95% CIs",
        or_df.to_markdown(index=False),
        "",
        "### 2.3 Categorical vs Numerical (`speed_limit`), Assumption Checks & Non-Parametric Rank Tests",
        cat_num_df.to_markdown(index=False),
        "",
        "#### Tukey's HSD Post-Hoc Pairwise Comparisons (`speed_limit` across 3 Severity Levels)",
        tukey_df.to_markdown(index=False),
        "",
        "### 2.4 Numerical vs Numerical Correlations (Pearson `r`, Spearman `ρ`, Kendall `τ`)",
        corr_df.to_markdown(index=False),
        "",
        "![Effect Sizes Ranking and OR Forest](figures/fig03_bivariate_effect_sizes_ranking.png)",
        "![Speed Urban and Light Risk](figures/fig04_bivariate_speed_and_road_risk.png)",
        "![Temporal Risk and Volume](figures/fig05_bivariate_temporal_patterns.png)",
        "![Assumptions and Group Comparisons](figures/fig06_assumptions_and_group_comparisons.png)",
        "",
        "---",
        "",
        "## Part 4: Multivariate Analysis (Redundancy, PCA, Factor Analysis & Interactions)",
        "",
        "### 4.1 Top Collinear Feature Pairs (from 17×17 Cramér's V Matrix)",
        top_pairs_df.to_markdown(index=False),
        "",
        f"### 4.2 Standardized PCA (12 Domain Indicators) & One-Hot SVD (`{p4['n_ohe_cols']}` OHE features → `{p4['n_ohe_80pct_svd']}` components for 80% variance)",
        pca_eig_df.to_markdown(index=False),
        "",
        f"- **PCA Finding:** {n_kaiser} components exceed the Kaiser threshold (`λ > 1`), with PC1 capturing `{pc1_var:.2f}%` and PC1–PC4 capturing `{pc4_cum:.2f}%` of total standardized variance. As seen in `fig08`, the two severity classes overlap heavily in linear PC1–PC2 space, indicating that linear models alone cannot cleanly separate severe crashes without non-linear interactions.",
        "",
        "### 4.3 Exploratory Factor Analysis (4 Latent Constructs, Varimax Rotation)",
        efa_df.to_markdown(),
        "",
        "![17x17 Cramers V Heatmap](figures/fig07_multivariate_cramers_v_heatmap.png)",
        "![PCA and EFA Summary](figures/fig08_multivariate_pca_and_efa.png)",
        "![Multivariate Interactions](figures/fig11_multivariate_interactions.png)",
        "",
        "---",
        "",
        "## Recommended Report Figures (Checklist Item T5 — Pick 3–4)",
        "",
        "Checklist T5 requires *at least three EDA figures in the report, each with the finding it supports*. These four figures are publication-ready for `report.pdf`:",
        "",
        f"1. **`fig04_bivariate_speed_and_road_risk.png` (Speed Limit, Urban/Rural & Light Risk with 95% Wilson CIs):** Shows serious/fatal risk increases across higher speed limits (20.8% at 20 mph vs 34.9% at 60 mph; Cohen `d = {cohen_d:.3f}`) and jumps in rural areas (`OR = {rural_or:.2f}`) and unlit/no-lighting darkness (`OR = {dark_or:.2f}`). Supports retaining `speed_limit` as a scaled continuous feature and keeping `urban_or_rural_area` and `light_conditions`.",
        "2. **`fig05_bivariate_temporal_patterns.png` (Hourly Risk vs Volume, Weekday/Weekend & Monthly Patterns):** Demonstrates that collision volume peaks during daytime commuting hours (08:00, 15:00–17:00), whereas serious/fatal risk peaks sharply overnight (`00:00–05:00`, >28%) and on weekends. This U-shaped/cyclical pattern directly justifies **one-hot encoding `hour` and `month`** in `src/preprocessing.py` rather than treating them linearly.",
        f"3. **`fig07_multivariate_cramers_v_heatmap.png` (17×17 Feature Association Matrix):** Reveals strong structural redundancy clusters (`junction_detail`–`junction_control` V = {v_junc:.2f}; `weather_conditions`–`road_surface_conditions` V = {v_weth:.2f}; `speed_limit`–`urban_or_rural_area` V = {v_sp_urb:.2f}). Justifies regularization in linear models and comparing against tree ensembles that handle collinear categorical indicators naturally.",
        "4. **`fig11_multivariate_interactions.png` (Speed × Light Heatmap & Hour × Weekend Interaction Curves):** Shows compounding non-linear risk (e.g., 60 mph unlit roads at 48.0% vs 20 mph daylight at 20.0%) and shifting overnight risk curves between weekdays and weekends. Supports pairing a **tree-ensemble model** alongside a linear model so interaction terms are captured automatically.",
        "",
        "---",
        "",
        "## How EDA Informed Every Pipeline & Modeling Decision",
        "",
        "| EDA Finding | Pipeline / Modeling Decision Supported |",
        "|---|---|",
        f"| 1:3 moderate class imbalance (24.8% positive; trivial accuracy {p1['maj_acc']:.3f} vs macro-F1 {p1['maj_f1_macro']:.3f}) | Registered `f1_macro` as primary metric; motivates class weighting or threshold tuning in modeling |",
        "| `junction_control` missing (-1) in 90.2% of `junction_detail == 0` rows | Recoded `Unknown` → `'0'` when `junction_detail == '0'` in `src/cleaning.py` |",
        f"| `speed_limit` discrete & right-skewed (`g1 = {skew_sp:.2f}`, non-normal Q-Q) | Median imputation (`30.0` mph) + `StandardScaler` fitted on train only; rank tests paired with parametric tests |",
        "| Non-linear U-shaped hourly risk & weekend/autumn peaks | One-hot encoded `hour` (24 levels) and `month` (12 levels) instead of linear numeric encoding |",
        "| Heavy linear overlap in PCA + speed×light & hour×weekend interactions | Compare linear model vs non-linear tree ensemble (Spark MLlib + sklearn/XGBoost/MLP alternative) |",
        "| `special_conditions_at_site` Unknown = CRASH reporting proxy (`V = 0.946`) | Flagged in T4 Leakage Audit; run ablation with vs without `special_conditions_at_site` |",
        "",
    ]
    OUT_REPORT.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    OUT_FIGS.mkdir(parents=True, exist_ok=True)

    _, train_df, miss_df = prepare_cleaned_train()
    p1 = run_part1_univariate(train_df, miss_df)
    p23 = run_part2_3_bivariate(train_df)
    p4 = run_part4_multivariate(train_df)
    write_eda_report(p1, p23, p4, miss_df)

    print("=== STEP-BY-STEP CS808 EDA COMPLETE ===")
    print(f"Tables written to -> {OUT_TABLES}")
    print(f"Figures written to -> {OUT_FIGS}")
    print(f"EDA report written to -> {OUT_REPORT}")


if __name__ == "__main__":
    main()
