"""
training/train_crop_model.py
Trains a RandomForest crop recommendation model on district soil profiles.
Outputs: models/crop_model.pkl, models/label_encoder.pkl, models/soil_encoder.pkl
Run: python training/train_crop_model.py
"""
import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, MultiLabelBinarizer
from sklearn.model_selection import cross_val_score
from sklearn.impute import KNNImputer
import joblib

CLEANED_DIR = "cleaned_data"
DATA_DIR    = "data"
MODELS_DIR  = "models"
os.makedirs(MODELS_DIR, exist_ok=True)

FEATURE_COLS = [
    "N_Deficiency_Pct", "P_Deficiency_Pct", "K_Deficiency_Pct",
    "OC_Deficiency_Pct", "S_Deficiency_Pct",
    "Fe_Deficiency_Pct", "Zn_Deficiency_Pct",
    "Cu_Deficiency_Pct", "Mn_Deficiency_Pct", "B_Deficiency_Pct",
    "Data_Confidence",
    "pH_Acidic_Pct", "pH_Neutral_Pct", "pH_Alkaline_Pct",
    "EC_Saline_Pct",
]


def encode_soil_types(soil_series: pd.Series):
    """MultiLabelBinarizer for semicolon-separated soil types."""
    def split_soils(s):
        if pd.isna(s) or str(s).strip() == "":
            return ["Unknown"]
        return [x.strip() for x in str(s).replace(",", ";").split(";") if x.strip()]

    lists = soil_series.apply(split_soils)
    mlb   = MultiLabelBinarizer(sparse_output=False)
    encoded = mlb.fit_transform(lists)
    cols  = [f"soil_{c.replace(' ', '_')}" for c in mlb.classes_]
    return pd.DataFrame(encoded, columns=cols, index=soil_series.index), mlb


def build_features(nutrient_df: pd.DataFrame):
    """
    Build the feature matrix from the cleaned nutrient dataset.
    Returns X (DataFrame), soil_mlb.
    """
    df = nutrient_df.copy()

    # Ensure pct columns exist (they're created during preprocessing)
    for base, total_cols in [
        ("pH_Acidic",   ["pH_Acidic", "pH_Neutral", "pH_Alkaline"]),
        ("pH_Neutral",  ["pH_Acidic", "pH_Neutral", "pH_Alkaline"]),
        ("pH_Alkaline", ["pH_Acidic", "pH_Neutral", "pH_Alkaline"]),
        ("EC_Saline",   ["EC_Saline", "EC_NonSaline"]),
    ]:
        pct_col = f"{base}_Pct"
        if pct_col not in df.columns:
            present = [c for c in total_cols if c in df.columns]
            if present:
                totals = df[present].sum(axis=1).replace(0, np.nan)
                if base in df.columns:
                    df[pct_col] = df[base] / totals * 100

    # Soil encoding
    if "Soil_Type" in df.columns:
        soil_encoded, soil_mlb = encode_soil_types(df["Soil_Type"])
        soil_encoded.index = df.index
    else:
        soil_encoded = pd.DataFrame(index=df.index)
        soil_mlb = None

    # Numeric features
    feat_present = [c for c in FEATURE_COLS if c in df.columns]
    X = pd.concat([df[feat_present].reset_index(drop=True),
                   soil_encoded.reset_index(drop=True)], axis=1)

    return X, soil_mlb


def prepare_training_data():
    """Join nutrient data with district crop labels."""
    nutrient = pd.read_csv(os.path.join(CLEANED_DIR, "nutrient_clean.csv"))
    crops    = pd.read_csv(os.path.join(DATA_DIR, "india_district_crops.csv"))

    # Normalise keys
    nutrient["_state_key"]    = nutrient["State"].str.strip().str.upper()
    nutrient["_district_key"] = nutrient["District"].str.strip().str.upper()
    crops["_state_key"]       = crops["State/UT"].str.strip().str.upper()
    crops["_district_key"]    = crops["District"].str.strip().str.upper()

    merged = nutrient.merge(
        crops[["_state_key", "_district_key", "Crops"]],
        on=["_state_key", "_district_key"],
        how="inner",
    )
    print(f"Training rows after merge: {len(merged)} (nutrient={len(nutrient)}, crops={len(crops)})")

    # Expand: one row per crop
    rows = []
    for _, row in merged.iterrows():
        for crop in str(row["Crops"]).split(","):
            crop = crop.strip()
            if crop:
                r = row.to_dict()
                r["_crop"] = crop
                rows.append(r)

    expanded = pd.DataFrame(rows)
    print(f"Expanded training rows: {len(expanded)} unique crops: {expanded['_crop'].nunique()}")
    return expanded


def train():
    expanded = prepare_training_data()

    # Encode labels
    le = LabelEncoder()
    y  = le.fit_transform(expanded["_crop"].values)

    # Features
    X, soil_mlb = build_features(expanded)
    print(f"Feature matrix: {X.shape}")

    # KNN Imputation (Issue 4: replace mean/median with neighbour-aware imputation)
    # Drop columns that are entirely NaN before fitting
    valid_cols = [i for i in range(X.shape[1])
                  if not np.all(np.isnan(X.values.astype(float)[:, i]))]
    X_clean = X.iloc[:, valid_cols]
    feat_names_clean = [list(X.columns)[i] for i in valid_cols]

    imputer = KNNImputer(n_neighbors=5)
    X_arr   = imputer.fit_transform(X_clean.values.astype(float))

    # Train
    clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=20,
        min_samples_leaf=2,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42,
    )
    clf.fit(X_arr, y)

    # Cross-val
    cv_scores = cross_val_score(clf, X_arr, y, cv=5, scoring="accuracy", n_jobs=-1)
    print(f"5-fold CV accuracy: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

    # Feature importance
    feat_names = list(X.columns)
    importances = dict(zip(feat_names_clean, clf.feature_importances_))

    # Save
    joblib.dump(clf,              os.path.join(MODELS_DIR, "crop_model.pkl"))
    joblib.dump(le,               os.path.join(MODELS_DIR, "label_encoder.pkl"))
    joblib.dump(soil_mlb,         os.path.join(MODELS_DIR, "soil_encoder.pkl"))
    joblib.dump(imputer,          os.path.join(MODELS_DIR, "feature_imputer.pkl"))
    joblib.dump(feat_names_clean, os.path.join(MODELS_DIR, "feature_names.pkl"))

    # Save feature importance
    with open(os.path.join(MODELS_DIR, "feature_importance.json"), "w") as f:
        sorted_imp = dict(sorted(importances.items(), key=lambda x: -x[1]))
        json.dump(sorted_imp, f, indent=2)

    print("Models saved to models/")
    return clf, le, cv_scores


if __name__ == "__main__":
    train()
