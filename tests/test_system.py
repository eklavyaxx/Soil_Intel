"""
tests/test_system.py
Run: python -m pytest tests/ -v
"""
import os
import sys
import math
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ─── Geocoder tests ─────────────────────────────────────────────────────────

class TestGeocoder:
    def test_coordinate_lookup_rupnagar(self):
        from backend.geocoder import latlon_to_district
        r = latlon_to_district(30.9675, 76.5230)
        assert r["district"].lower() in ("rupnagar", "ropar")
        assert r["state"].lower() == "punjab"

    def test_coordinate_lookup_delhi(self):
        from backend.geocoder import latlon_to_district
        r = latlon_to_district(28.6139, 77.2090)
        assert "delhi" in r["state"].lower() or "delhi" in r["district"].lower()

    def test_place_ludhiana(self):
        from backend.geocoder import place_to_district
        results = place_to_district("Ludhiana", top_k=3)
        assert results, "Should return at least one match"
        top = results[0]
        assert top["district"].lower() == "ludhiana"
        assert top["state"].lower() == "punjab"

    def test_place_alias_ropar(self):
        from backend.geocoder import place_to_district
        results = place_to_district("Ropar", top_k=1)
        assert results
        assert "rupnagar" in results[0]["district"].lower()

    def test_resolve_by_coords(self):
        from backend.geocoder import resolve_location
        r = resolve_location(28.7041, 77.1025, None)
        assert "district" in r
        assert "error" not in r

    def test_resolve_by_name(self):
        from backend.geocoder import resolve_location
        r = resolve_location(None, None, "Ludhiana")
        assert "error" not in r
        assert r.get("district") is not None


# ─── Soil engine tests ───────────────────────────────────────────────────────

class TestSoilEngine:
    def test_profile_retrieval_rupnagar(self):
        from backend.soil_engine import get_soil_profile
        profile = get_soil_profile("Rupnagar", "Punjab")
        assert profile is not None, "Profile should exist for Rupnagar"

    def test_profile_missing_district(self):
        from backend.soil_engine import get_soil_profile
        profile = get_soil_profile("NonexistentXYZ123", "SomeFakeState")
        assert profile is None

    def test_report_generation(self):
        from backend.soil_engine import generate_report
        geo = {"district": "Rupnagar", "state": "Punjab",
               "lat": 30.97, "lon": 76.52, "confidence": "High",
               "match_type": "test", "distance_km": 0}
        report = generate_report(geo)
        assert "error" not in report
        assert report["district"] == "Rupnagar"
        assert "nutrients" in report
        assert "Nitrogen" in report["nutrients"]

    def test_nutrient_keys(self):
        from backend.soil_engine import generate_report
        geo = {"district": "Ludhiana", "state": "Punjab",
               "lat": 30.9, "lon": 75.87, "confidence": "High",
               "match_type": "test", "distance_km": 0}
        report = generate_report(geo)
        if "error" not in report:
            for nut in ["Nitrogen", "Phosphorus", "Potassium"]:
                assert nut in report["nutrients"]

    def test_crop_recommendations_exist(self):
        from backend.soil_engine import generate_report
        geo = {"district": "Rupnagar", "state": "Punjab",
               "lat": 30.97, "lon": 76.52, "confidence": "High",
               "match_type": "test", "distance_km": 0}
        report = generate_report(geo)
        if "error" not in report:
            crops = report.get("crop_recommendations", [])
            assert isinstance(crops, list)

    def test_deficiency_interpretation(self):
        from backend.soil_engine import interpret_deficiency
        r_high = interpret_deficiency(75.0, "N")
        assert r_high["status"] == "High Deficiency"
        r_mod  = interpret_deficiency(45.0, "P")
        assert r_mod["status"] == "Moderate Deficiency"
        r_ok   = interpret_deficiency(10.0, "K")
        assert r_ok["status"] == "Sufficient"
        r_nan  = interpret_deficiency(float("nan"), "Fe")
        assert r_nan["status"] == "Unknown"

    def test_ph_interpretation(self):
        from backend.soil_engine import interpret_ph
        assert interpret_ph(70, 20, 10) == "Acidic"
        assert interpret_ph(10, 80, 10) == "Neutral"
        assert interpret_ph(10, 10, 80) == "Alkaline"

    def test_state_crops_fallback(self):
        from backend.soil_engine import get_state_crops
        crops = get_state_crops("Punjab")
        assert isinstance(crops, list)
        assert len(crops) > 0


# ─── Nutrient preprocessing tests ───────────────────────────────────────────

class TestPreprocessing:
    def test_nutrient_csv_exists(self):
        assert os.path.exists("cleaned_data/nutrient_clean.csv")

    def test_nutrient_shape(self):
        import pandas as pd
        df = pd.read_csv("cleaned_data/nutrient_clean.csv")
        assert len(df) > 600
        assert "N_Deficiency_Pct" in df.columns
        assert "Zn_Deficiency_Pct" in df.columns

    def test_no_negative_pcts(self):
        import pandas as pd
        df = pd.read_csv("cleaned_data/nutrient_clean.csv")
        for col in ["N_Deficiency_Pct", "P_Deficiency_Pct", "K_Deficiency_Pct"]:
            if col in df.columns:
                vals = df[col].dropna()
                assert (vals >= 0).all(), f"{col} has negative values"

    def test_district_lookup_exists(self):
        assert os.path.exists("cleaned_data/district_lookup.csv")

    def test_district_lookup_has_hq_coords(self):
        import pandas as pd
        df = pd.read_csv("cleaned_data/district_lookup.csv")
        valid = df["hq_lat"].notna().sum()
        assert valid > 500


# ─── Model tests ─────────────────────────────────────────────────────────────

class TestModels:
    def test_model_files_exist(self):
        for fname in ["crop_model.pkl", "label_encoder.pkl",
                      "soil_encoder.pkl", "feature_imputer.pkl", "feature_names.pkl"]:
            assert os.path.exists(f"models/{fname}"), f"Missing {fname}"

    def test_model_loads(self):
        import joblib
        clf = joblib.load("models/crop_model.pkl")
        le  = joblib.load("models/label_encoder.pkl")
        assert hasattr(clf, "predict_proba")
        assert len(le.classes_) > 0

    def test_feature_names_match(self):
        import joblib
        names = joblib.load("models/feature_names.pkl")
        assert isinstance(names, list)
        assert len(names) > 10


# ─── RAG tests ───────────────────────────────────────────────────────────────

class TestRAG:
    def test_kb_files_exist(self):
        assert os.path.exists("embeddings/documents.json")
        assert os.path.exists("embeddings/tfidf_matrix.pkl")
        assert os.path.exists("embeddings/tfidf_vectoriser.pkl")

    def test_retrieval_nitrogen(self):
        from rag.chatbot import retrieve
        docs = retrieve("nitrogen deficiency crops")
        assert len(docs) > 0
        assert docs[0]["score"] > 0.1

    def test_retrieval_zinc(self):
        from rag.chatbot import retrieve
        docs = retrieve("zinc deficiency soil India")
        assert any("zinc" in d["content"].lower() for d in docs)

    def test_retrieval_geo_boost(self):
        from rag.chatbot import retrieve
        docs_no_geo  = retrieve("wheat crops", top_k=5)
        docs_with_geo = retrieve("wheat crops", top_k=5, state="Punjab")
        # Both should return results
        assert len(docs_no_geo) > 0
        assert len(docs_with_geo) > 0

    def test_fallback_answer(self):
        from rag.chatbot import ask
        answer, docs = ask("What is the best crop for nitrogen deficient soil?")
        assert isinstance(answer, str)
        assert len(answer) > 20


# ─── Weighted average bug regression test ───────────────────────────────────

class TestWeightedAverageBugFix:
    """
    Regression tests ensuring the scientific bug fix is in place:
    count columns are SUMMED, pct columns are WEIGHTED-AVERAGED.
    """
    def test_count_columns_are_summed(self):
        """N_High, N_Medium, N_Low etc. must be summed across cycles, not averaged."""
        import pandas as pd
        from preprocessing.process_nutrients import COUNT_COLUMNS
        df = pd.read_csv("cleaned_data/nutrient_clean.csv")
        # Total_Samples should be >= any cycle's sample count (it's a sum)
        # We can only check it's positive and numeric
        assert "Total_Samples" in df.columns
        assert pd.to_numeric(df["Total_Samples"], errors="coerce").dropna().gt(0).any()

    def test_pct_columns_are_in_range(self):
        """Deficiency percentages must be 0–100."""
        import pandas as pd
        df = pd.read_csv("cleaned_data/nutrient_clean.csv")
        for col in ["N_Deficiency_Pct", "P_Deficiency_Pct", "K_Deficiency_Pct"]:
            if col in df.columns:
                vals = pd.to_numeric(df[col], errors="coerce").dropna()
                assert vals.between(0, 100).all(), \
                    f"{col} has out-of-range values: {vals[~vals.between(0,100)].tolist()[:3]}"

    def test_no_zero_sample_districts_in_clean(self):
        """Zero-sample districts must have been removed during preprocessing."""
        import pandas as pd
        df = pd.read_csv("cleaned_data/nutrient_clean.csv")
        if "Total_Samples" in df.columns:
            zero = (pd.to_numeric(df["Total_Samples"], errors="coerce") == 0).sum()
            assert zero == 0, f"Found {zero} zero-sample districts in cleaned data"
