"""
preprocessing/process_nutrients.py
Cleans and aggregates the nutrient CSV, applies KNN imputation
for missing micronutrient values, and writes cleaned_data/nutrient_clean.csv.
Run once: python preprocessing/process_nutrients.py
"""
import os
import sys
import csv
import math

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from sklearn.impute import KNNImputer
from sklearn.preprocessing import LabelEncoder

DATA_DIR    = "data"
CLEANED_DIR = "cleaned_data"
os.makedirs(CLEANED_DIR, exist_ok=True)

# Columns that are COUNTS (summed across cycles, NOT weighted-averaged)
COUNT_COLUMNS = [
    "Total_Samples",
    "N_High", "N_Medium", "N_Low",
    "P_High", "P_Medium", "P_Low",
    "K_High", "K_Medium", "K_Low",
    "OC_High", "OC_Medium", "OC_Low",
    "S_Sufficient", "S_Deficient",
    "Fe_Sufficient", "Fe_Deficient",
    "Zn_Sufficient", "Zn_Deficient",
    "Cu_Sufficient", "Cu_Deficient",
    "B_Sufficient", "B_Deficient",
    "Mn_Sufficient", "Mn_Deficient",
    "pH_Alkaline", "pH_Neutral", "pH_Acidic",
    "EC_Saline", "EC_NonSaline",
]

# Percentage / ratio columns (weighted-averaged by Total_Samples)
PCT_COLUMNS = [
    "N_Deficiency_Pct",
    "P_Deficiency_Pct",
    "K_Deficiency_Pct",
    "OC_Deficiency_Pct",
    "S_Deficiency_Pct",
    "Fe_Deficiency_Pct",
    "Zn_Deficiency_Pct",
    "Cu_Deficiency_Pct",
    "B_Deficiency_Pct",
    "Mn_Deficiency_Pct",
    "Data_Confidence",
]

IMPUTE_COLUMNS = [
    "Fe_Deficiency_Pct", "Zn_Deficiency_Pct",
    "Cu_Deficiency_Pct", "B_Deficiency_Pct",
    "Mn_Deficiency_Pct", "OC_Deficiency_Pct",
    "S_Deficiency_Pct",
]


def weighted_avg(values, weights):
    """Weighted average, ignoring NaN pairs."""
    total_w = 0.0
    total_v = 0.0
    for v, w in zip(values, weights):
        if not (math.isnan(v) or math.isnan(w)) and w > 0:
            total_w += w
            total_v += v * w
    if total_w == 0:
        return float("nan")
    return total_v / total_w


def aggregate_district(grp: pd.DataFrame) -> pd.Series:
    """
    Aggregate multiple cycles for one district.
    Count columns → sum.
    Pct columns   → weighted average by Total_Samples.
    Soil_Type     → most common non-null.
    """
    result = {}

    # Counts
    for col in COUNT_COLUMNS:
        if col in grp.columns:
            result[col] = grp[col].sum(skipna=True)

    # Percentages (weighted)
    weights = grp["Total_Samples"].fillna(0).values
    for col in PCT_COLUMNS:
        if col in grp.columns:
            result[col] = weighted_avg(grp[col].fillna(float("nan")).values, weights)

    # Soil type – most frequent
    if "Soil_Type" in grp.columns:
        st = grp["Soil_Type"].dropna()
        result["Soil_Type"] = st.mode().iloc[0] if not st.empty else ""

    return pd.Series(result)


def run():
    df = pd.read_csv(os.path.join(DATA_DIR, "nutrient.csv"))
    # Coerce all numeric columns
    for col in COUNT_COLUMNS + PCT_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    print(f"Loaded {len(df)} rows, {df['District'].nunique()} districts")

    # Normalise names
    df["State"]    = df["State"].str.strip().str.title()
    df["District"] = df["District"].str.strip().str.title()

    # Drop rows with zero Total_Samples
    zero_sample = df["Total_Samples"] == 0
    print(f"Dropping {zero_sample.sum()} zero-sample rows")
    df = df[~zero_sample].copy()

    # Aggregate by State+District (across all cycles)
    grp = df.groupby(["State", "District"], as_index=True).apply(
        aggregate_district, include_groups=False
    ).reset_index()

    print(f"After aggregation: {len(grp)} districts")

    # -----------------------------------------------------------------------
    # Recompute deficiency pcts from counts where pct is NaN
    # -----------------------------------------------------------------------
    def pct(low_col, total_col):
        has_data = grp[total_col] > 0
        computed = (grp[low_col] / grp[total_col] * 100).where(has_data)
        if "Deficiency_Pct" in low_col.replace("_Low", "_Deficiency_Pct"):
            pct_col = low_col.replace("_Low", "_Deficiency_Pct")
            if pct_col in grp.columns:
                grp[pct_col] = grp[pct_col].fillna(computed)

    for nutrient in ["N", "P", "K", "OC"]:
        low_col   = f"{nutrient}_Low"
        pct_col   = f"{nutrient}_Deficiency_Pct"
        total_col = "Total_Samples"
        if low_col in grp.columns and pct_col in grp.columns:
            has_data = grp[total_col] > 0
            computed = (grp[low_col] / grp[total_col] * 100).where(has_data)
            grp[pct_col] = grp[pct_col].fillna(computed)

    # -----------------------------------------------------------------------
    # KNN Imputation for micronutrient deficiency columns
    # -----------------------------------------------------------------------
    impute_present = [c for c in IMPUTE_COLUMNS if c in grp.columns]
    context_cols   = [c for c in PCT_COLUMNS if c in grp.columns and c not in impute_present]
    all_numeric    = context_cols + impute_present

    X = grp[all_numeric].copy()
    X = X.apply(pd.to_numeric, errors="coerce")
    # Drop columns that are entirely NaN (imputer would fail)
    valid_cols = [c for c in all_numeric if not X[c].isna().all()]
    X = X[valid_cols]

    imputer = KNNImputer(n_neighbors=5)
    imputed_arr = imputer.fit_transform(X.values)
    for i, col in enumerate(valid_cols):
        grp[col] = imputed_arr[:, i]

    print(f"Imputed {impute_present}")

    # -----------------------------------------------------------------------
    # pH / EC percentage columns derived from counts
    # -----------------------------------------------------------------------
    for ph_col in ["pH_Acidic", "pH_Neutral", "pH_Alkaline"]:
        if ph_col in grp.columns:
            ph_total = grp[["pH_Acidic", "pH_Neutral", "pH_Alkaline"]].sum(axis=1)
            grp[ph_col + "_Pct"] = (grp[ph_col] / ph_total.replace(0, float("nan")) * 100)

    for ec_col in ["EC_Saline", "EC_NonSaline"]:
        if ec_col in grp.columns:
            ec_total = grp[["EC_Saline", "EC_NonSaline"]].sum(axis=1)
            grp[ec_col + "_Pct"] = (grp[ec_col] / ec_total.replace(0, float("nan")) * 100)

    # -----------------------------------------------------------------------
    # Data_Confidence bucket
    # -----------------------------------------------------------------------
    def confidence_bucket(val):
        if pd.isna(val):
            return "Unknown"
        if val >= 0.75:
            return "High"
        if val >= 0.4:
            return "Moderate"
        return "Low"

    grp["Confidence_Level"] = grp["Data_Confidence"].apply(confidence_bucket)

    out_path = os.path.join(CLEANED_DIR, "nutrient_clean.csv")
    grp.to_csv(out_path, index=False)
    print(f"Saved → {out_path}")


if __name__ == "__main__":
    run()
