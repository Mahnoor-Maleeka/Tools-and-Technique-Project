"""Deterministic stratified train/test ID split and validation pipeline.

Extracts ID and label columns from a PySpark-like DataFrame into a sorted
pandas DataFrame, splits them into stratified train and test sets using a
fixed random seed, validates split integrity, and exports the resulting ID
sets to CSV files.

Functions:
    load_id_frame: Select ID and label columns, convert to pandas, and sort
        deterministically by ID.
    make_split: Split a DataFrame into stratified train and test sets and
        reset index values.
    check_split: Verify disjoint IDs, row conservation, test share bounds,
        and class balance tolerance across train and test splits.
    save_split: Write train and test ID series to CSV files in OUT_DIR.

Constants:
    SEED: Random seed for reproducible splitting.
    TEST_SHARE: Target fraction of records assigned to the test set.
    RATE_TOL: Maximum allowed label mean deviation from the overall rate.
    SHARE_MIN: Lower bound for acceptable test set share.
    SHARE_MAX: Upper bound for acceptable test set share.
    OUT_DIR: Output directory for exported train/test ID CSV files.
"""
import pandas as pd
import os
from sklearn.model_selection import train_test_split

SEED = 808                      # every random choice below uses this
TEST_SHARE = 0.25
RATE_TOL = 0.01
SHARE_MIN, SHARE_MAX = 0.10, 0.40
OUT_DIR = "results"
def load_id_frame(df,label_col= 'serious_or_fatal',id_col = 'collision_index',):
    full_df = df.select(id_col,label_col).toPandas()
    full_df = full_df.sort_values(by = id_col).reset_index(drop=True)
    return full_df

def make_split(full_df ,label_col= 'serious_or_fatal',test_share=TEST_SHARE,seed = SEED): 
    train_df , test_df = train_test_split(full_df,test_size=test_share,random_state=seed,stratify=full_df[label_col])
    
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    return train_df, test_df
def check_split(train_df,test_df,full_df ,label_col= 'serious_or_fatal',id_col = 'collision_index',rate_tol=RATE_TOL):
    problems = []
    train_ids = set(train_df[id_col])
    test_ids = set(test_df[id_col])
    full_ids = set(full_df[id_col])
    overlap = train_ids & test_ids
    if overlap:
        problems.append(f"{len(overlap)} ids appear in both train and test")
    if len(train_df) + len(test_df) != len(full_df):
        problems.append(f"row counts do not add up: {len(train_df)} + {len(test_df)} != {len(full_df)}")
    missing = full_ids - (train_ids | test_ids)
    if missing:
        problems.append(f"{len(missing)} ids are in neither part")
    share = len(test_df) / len(full_df)
    if not (SHARE_MIN <= share <= SHARE_MAX):
        problems.append(f"test share {share:.3f} is outside [{SHARE_MIN}, {SHARE_MAX}]")
    overall = full_df[label_col].mean()
    rates = {"train": train_df[label_col].mean(), "test": test_df[label_col].mean()}
    for name, rate in rates.items():
        if abs(rate - overall) > rate_tol:
            problems.append(f"{name} positive rate {rate:.4f} differs from overall {overall:.4f} by more than {rate_tol}")
    
    if problems:
        raise AssertionError("split failed checks:\n" + "\n".join(problems))
    print(f"split checks passed: train {len(train_df)}, test {len(test_df)} (share {share:.3f}); "
          f"positive rate train {rates['train']:.4f}, test {rates['test']:.4f}, overall {overall:.4f}") 

def save_split(train_df,test_df,id_col ='serious_or_fatal' ):
    os.makedirs(OUT_DIR,exist_ok=True)
    train_df[id_col].to_csv(os.path.join(OUT_DIR,"train_ids.csv"),index=False)
    test_df[id_col].to_csv(os.path.join(OUT_DIR,"test_ids.csv"),index=False)