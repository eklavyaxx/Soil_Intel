"""
backend/soil_engine.py
Retrieves soil profiles, runs crop prediction, and generates structured reports.
"""
from __future__ import annotations

import os
import sys
import json
import math
from typing import Optional, Dict, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import joblib

CLEANED_DIR = os.path.join(os.path.dirname(__file__), "..", "cleaned_data")
MODELS_DIR  = os.path.join(os.path.dirname(__file__), "..", "models")
DATA_DIR    = os.path.join(os.path.dirname(__file__), "..", "data")

# ---------------------------------------------------------------------------
# Lazy-loaded globals
# ---------------------------------------------------------------------------
_nutrient_df:   Optional[pd.DataFrame] = None
_crop_model     = None
_label_encoder  = None
_soil_encoder   = None
_feat_imputer   = None
_feat_names:    Optional[List[str]]    = None
_feat_importance: Optional[Dict]       = None
_state_crops_df: Optional[pd.DataFrame] = None


def _load_nutrient() -> pd.DataFrame:
    global _nutrient_df
    if _nutrient_df is None:
        df = pd.read_csv(os.path.join(CLEANED_DIR, "nutrient_clean.csv"))
        df["_state_key"]    = df["State"].str.strip().str.upper()
        df["_district_key"] = df["District"].str.strip().str.upper()
        _nutrient_df = df
    return _nutrient_df


def _load_models():
    global _crop_model, _label_encoder, _soil_encoder, _feat_imputer, _feat_names, _feat_importance
    if _crop_model is None:
        _crop_model    = joblib.load(os.path.join(MODELS_DIR, "crop_model.pkl"))
        _label_encoder = joblib.load(os.path.join(MODELS_DIR, "label_encoder.pkl"))
        _soil_encoder  = joblib.load(os.path.join(MODELS_DIR, "soil_encoder.pkl"))
        _feat_imputer  = joblib.load(os.path.join(MODELS_DIR, "feature_imputer.pkl"))
        _feat_names    = joblib.load(os.path.join(MODELS_DIR, "feature_names.pkl"))
        with open(os.path.join(MODELS_DIR, "feature_importance.json")) as f:
            _feat_importance = json.load(f)


def _load_state_crops() -> pd.DataFrame:
    global _state_crops_df
    if _state_crops_df is None:
        _state_crops_df = pd.read_csv(os.path.join(DATA_DIR, "state_crops.csv"))
        _state_crops_df["_state_key"] = _state_crops_df["State"].str.strip().str.upper()
    return _state_crops_df


# ---------------------------------------------------------------------------
# Soil profile retrieval
# ---------------------------------------------------------------------------

def get_soil_profile(district: str, state: str) -> Optional[pd.Series]:
    """
    Returns the soil nutrient row for a district/state.
    Multi-level fallback so no result is silently dropped (Issue 2 fix).
    """
    df = _load_nutrient()

    d_key = district.strip().upper()
    s_key = state.strip().upper()

    # 1. Exact district + state
    mask = (df["_district_key"] == d_key) & (df["_state_key"] == s_key)
    if mask.any():
        return df[mask].iloc[0]

    # 2. District-only (any state)
    mask_d = df["_district_key"] == d_key
    if mask_d.any():
        return df[mask_d].iloc[0]

    # 3. State-only – return any district from that state (best data_confidence)
    mask_s = df["_state_key"] == s_key
    if mask_s.any():
        sub = df[mask_s]
        if "Data_Confidence" in sub.columns:
            return sub.sort_values("Data_Confidence", ascending=False).iloc[0]
        return sub.iloc[0]

    # 4. Partial district name match (prefix ≥ 4 chars)
    prefix = d_key[:min(5, len(d_key))]
    mask_p = df["_district_key"].str.startswith(prefix)
    if mask_p.any():
        return df[mask_p].iloc[0]

    # 5. Fuzzy district name match
    import difflib
    best_score, best_idx = 0.0, None
    for idx, row_d in enumerate(df["_district_key"].values):
        sc = difflib.SequenceMatcher(None, d_key, str(row_d)).ratio()
        if sc > best_score:
            best_score, best_idx = sc, idx
    if best_score >= 0.6 and best_idx is not None:
        return df.iloc[best_idx]

    return None


# ---------------------------------------------------------------------------
# Nutrient interpretation
# ---------------------------------------------------------------------------

def interpret_deficiency(pct: float, nutrient: str) -> Dict:
    """Return status label and description for a deficiency percentage."""
    if math.isnan(pct):
        return {"status": "Unknown", "color": "gray", "icon": "❓"}
    if pct >= 60:
        return {"status": "High Deficiency", "color": "#e74c3c", "icon": "🔴"}
    if pct >= 30:
        return {"status": "Moderate Deficiency", "color": "#f39c12", "icon": "🟡"}
    return {"status": "Sufficient", "color": "#27ae60", "icon": "🟢"}


def interpret_ph(acidic_pct: float, neutral_pct: float, alkaline_pct: float) -> str:
    vals = {"Acidic": acidic_pct, "Neutral": neutral_pct, "Alkaline": alkaline_pct}
    dominant = max(vals, key=lambda k: vals[k] if not math.isnan(vals[k]) else -1)
    return dominant


def interpret_ec(saline_pct: float) -> str:
    if math.isnan(saline_pct):
        return "Unknown"
    return "Saline" if saline_pct >= 50 else "Non-Saline"


# ---------------------------------------------------------------------------
# Crop recommendation
# ---------------------------------------------------------------------------

def build_feature_vector(profile: pd.Series) -> np.ndarray:
    """Build the model feature vector from a soil profile Series."""
    _load_models()

    from training.train_crop_model import FEATURE_COLS

    # Pct columns derivation
    row = profile.to_dict()
    for base, total_cols in [
        ("pH_Acidic",   ["pH_Acidic", "pH_Neutral", "pH_Alkaline"]),
        ("pH_Neutral",  ["pH_Acidic", "pH_Neutral", "pH_Alkaline"]),
        ("pH_Alkaline", ["pH_Acidic", "pH_Neutral", "pH_Alkaline"]),
        ("EC_Saline",   ["EC_Saline", "EC_NonSaline"]),
    ]:
        pct_col = f"{base}_Pct"
        if pct_col not in row or pd.isna(row.get(pct_col)):
            total = sum(float(row.get(c, 0) or 0) for c in total_cols)
            if total > 0 and base in row and not pd.isna(row.get(base)):
                row[pct_col] = float(row[base]) / total * 100
            else:
                row[pct_col] = float("nan")

    # Soil encoding
    soil_type = str(row.get("Soil_Type", ""))
    soils = [x.strip() for x in soil_type.replace(",", ";").split(";") if x.strip()] or ["Unknown"]
    soil_encoded = _soil_encoder.transform([soils])[0]
    soil_cols = [f"soil_{c.replace(' ', '_')}" for c in _soil_encoder.classes_]

    # Numeric features
    feat_vals = []
    soil_dict = dict(zip(soil_cols, soil_encoded))

    for name in _feat_names:
        if name in soil_dict:
            feat_vals.append(float(soil_dict[name]))
        elif name in row:
            try:
                feat_vals.append(float(row[name]) if not pd.isna(row[name]) else float("nan"))
            except (ValueError, TypeError):
                feat_vals.append(float("nan"))
        else:
            feat_vals.append(float("nan"))

    X = np.array([feat_vals])
    X_imp = _feat_imputer.transform(X)
    return X_imp


def predict_crops(profile: pd.Series, top_k: int = 3) -> List[Dict]:
    """Return top-k crop recommendations with probabilities and explanations."""
    _load_models()

    X = build_feature_vector(profile)
    proba = _crop_model.predict_proba(X)[0]

    top_idx = np.argsort(proba)[::-1][:top_k]
    results = []
    for idx in top_idx:
        crop = _label_encoder.inverse_transform([idx])[0]
        prob = float(proba[idx]) * 100
        explanation = _generate_explanation(profile, crop, prob)
        results.append({
            "crop":         crop,
            "probability":  round(prob, 1),
            "explanation":  explanation,
        })
    return results


def _generate_explanation(profile: pd.Series, crop: str, prob: float) -> str:
    """Rule-based explanation from feature importances and soil values."""
    _load_models()

    reasons = []

    def safe_val(key):
        v = profile.get(key)
        try:
            return float(v) if v is not None and not pd.isna(v) else None
        except (ValueError, TypeError):
            return None

    # Top contributing features
    n_def = safe_val("N_Deficiency_Pct")
    p_def = safe_val("P_Deficiency_Pct")
    k_def = safe_val("K_Deficiency_Pct")
    ph_acid = safe_val("pH_Acidic_Pct") or safe_val("pH_Acidic")
    ph_alk  = safe_val("pH_Alkaline_Pct") or safe_val("pH_Alkaline")
    ec      = safe_val("EC_Saline_Pct") or safe_val("EC_Saline")

    if n_def is not None:
        if n_def < 30:
            reasons.append("low nitrogen deficiency (favorable for most crops)")
        elif n_def > 60:
            reasons.append("high nitrogen deficiency (nitrogen-tolerant crop preferred)")

    if p_def is not None and p_def < 35:
        reasons.append("adequate phosphorus levels")

    if k_def is not None and k_def < 30:
        reasons.append("sufficient potassium availability")

    if ph_acid is not None:
        dom = "acidic" if (ph_acid or 0) > 40 else ("alkaline" if (ph_alk or 0) > 40 else "neutral")
        reasons.append(f"{dom} soil pH profile")

    if ec is not None and ec < 20:
        reasons.append("low salinity (non-saline soil)")

    soil = str(profile.get("Soil_Type", ""))
    if soil and soil != "nan":
        reasons.append(f"soil type: {soil[:60]}")

    if not reasons:
        reasons.append("historical crop distribution in similar soil profiles")

    return "Recommended because: " + "; ".join(reasons[:3]) + "."


# ---------------------------------------------------------------------------
# Fallback state-level crop suggestions
# ---------------------------------------------------------------------------

def get_state_crops(state: str) -> List[str]:
    df = _load_state_crops()
    mask = df["_state_key"] == state.strip().upper()
    if mask.any():
        return df[mask]["Crop_Name"].dropna().unique().tolist()[:15]
    return []


# ---------------------------------------------------------------------------
# Full report generation
# ---------------------------------------------------------------------------

def generate_report(location_result: Dict) -> Dict:
    """
    Given a geocode result dict, returns a complete soil intelligence report.
    """
    district = location_result.get("district", "")
    state    = location_result.get("state", "")
    lat      = location_result.get("lat")
    lon      = location_result.get("lon")

    profile = get_soil_profile(district, state)

    if profile is None:
        return {
            "error":    f"No soil data found for {district}, {state}.",
            "district": district,
            "state":    state,
        }

    def sv(key):
        v = profile.get(key)
        try:
            return float(v) if v is not None and not pd.isna(v) else None
        except (ValueError, TypeError):
            return None

    # Nutrient summary
    nutrients = {}
    for nut, key in [
        ("Nitrogen",    "N_Deficiency_Pct"),
        ("Phosphorus",  "P_Deficiency_Pct"),
        ("Potassium",   "K_Deficiency_Pct"),
        ("Organic Carbon", "OC_Deficiency_Pct"),
        ("Sulfur",      "S_Deficiency_Pct"),
        ("Iron",        "Fe_Deficiency_Pct"),
        ("Zinc",        "Zn_Deficiency_Pct"),
        ("Copper",      "Cu_Deficiency_Pct"),
        ("Boron",       "B_Deficiency_Pct"),
        ("Manganese",   "Mn_Deficiency_Pct"),
    ]:
        val = sv(key)
        nutrients[nut] = {
            "deficiency_pct": round(val, 1) if val is not None else None,
            **interpret_deficiency(val if val is not None else float("nan"), nut),
        }

    # pH / EC
    ph_dom = interpret_ph(
        sv("pH_Acidic_Pct") or sv("pH_Acidic") or float("nan"),
        sv("pH_Neutral_Pct") or sv("pH_Neutral") or float("nan"),
        sv("pH_Alkaline_Pct") or sv("pH_Alkaline") or float("nan"),
    )
    ec_status = interpret_ec(sv("EC_Saline_Pct") or sv("EC_Saline") or float("nan"))

    # Crop recommendations
    try:
        crops = predict_crops(profile, top_k=3)
    except Exception as e:
        crops = []
        state_fallback = get_state_crops(state)
        crops = [{"crop": c, "probability": None, "explanation": "State-level fallback."} for c in state_fallback[:3]]

    # State-level fallback crops for reference
    state_crops = get_state_crops(state)

    return {
        "district":        district,
        "state":           state,
        "lat":             lat,
        "lon":             lon,
        "match_type":      location_result.get("match_type", ""),
        "confidence":      location_result.get("confidence", ""),
        "distance_km":     location_result.get("distance_km", 0),
        "soil_type":       str(profile.get("Soil_Type", "Unknown")),
        "ph_dominant":     ph_dom,
        "ec_status":       ec_status,
        "total_samples":   sv("Total_Samples"),
        "data_confidence": sv("Data_Confidence"),
        "confidence_level":str(profile.get("Confidence_Level", "")),
        "nutrients":       nutrients,
        "crop_recommendations": crops,
        "state_crops":     state_crops,
        "raw_profile":     profile.to_dict(),
    }
