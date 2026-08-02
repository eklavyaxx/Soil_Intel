"""
rag/build_kb.py  – v2
Builds a Latent Semantic Analysis (LSA) vector store for semantic retrieval.

Why LSA instead of TF-IDF (Issue 5 fix):
  TF-IDF is lexical (exact word match).
  LSA = TF-IDF + TruncatedSVD projects documents into a latent topic space,
  capturing semantic relationships between words (e.g. "improve phosphorus" ~
  "management of low phosphorus deficiency") without requiring a GPU or
  pre-trained models.  This is the correct offline-capable semantic approach.

  For users who CAN install sentence-transformers + faiss-cpu:
    A drop-in upgrade path is provided in rag/build_kb_sentence_transformers.py

Run: python rag/build_kb.py
"""
from __future__ import annotations

import os, sys, json, re

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
import joblib

DATA_DIR    = os.path.join(os.path.dirname(__file__), "..", "data")
CLEANED_DIR = os.path.join(os.path.dirname(__file__), "..", "cleaned_data")
EMB_DIR     = os.path.join(os.path.dirname(__file__), "..", "embeddings")
os.makedirs(EMB_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# Document generators
# ─────────────────────────────────────────────────────────────────────────────

def _clean_text(text: str) -> str:
    """Remove non-ASCII (Odia/Bengali script etc.) and normalise whitespace."""
    text = re.sub(r"[^\x00-\x7F]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def gen_state_crop_docs(df: pd.DataFrame):
    docs = []
    for _, row in df.iterrows():
        state = str(row.get("State", "")).strip()
        crop  = str(row.get("Crop_Name", "")).strip()
        desc  = _clean_text(str(row.get("Full_Description", "")))
        var   = str(row.get("Variety", "")).strip()
        if not crop:
            continue
        content = (
            f"In {state}, the crop {crop} ({var}) is grown. "
            f"{desc} "
            f"This crop suits the soil and climate of {state}."
        )
        docs.append({"source": "state_crops", "content": content,
                     "metadata": {"state": state, "crop": crop}})
    return docs


def gen_district_crop_docs(df: pd.DataFrame):
    docs = []
    for _, row in df.iterrows():
        state    = str(row.get("State/UT", "")).strip()
        district = str(row.get("District", "")).strip()
        crops    = str(row.get("Crops", "")).strip()
        if not crops:
            continue
        content = (
            f"In {district} district of {state}, farmers cultivate: {crops}. "
            f"These crops are grown based on local soil nutrients, pH, and climate in {district}."
        )
        docs.append({"source": "district_crops", "content": content,
                     "metadata": {"state": state, "district": district, "crops": crops}})
    return docs


def gen_soil_interpretation_docs():
    return [
        {"source": "soil_guide", "content": (
            "Nitrogen deficiency in soil causes poor vegetative growth and yellowing of leaves. "
            "Nitrogen is essential for chlorophyll and protein synthesis. "
            "Crops like rice, wheat, and maize are heavy nitrogen feeders. "
            "When nitrogen deficiency percentage exceeds 60 percent, urea or ammonium sulphate fertilisers are recommended. "
            "Leguminous crops such as groundnut, moong, chickpea, and soybean fix atmospheric nitrogen, "
            "enriching the soil and reducing nitrogen deficiency for subsequent crops. "
            "Green manuring with dhaincha or sunn hemp also improves nitrogen levels."
        ), "metadata": {"nutrient": "Nitrogen"}},
        {"source": "soil_guide", "content": (
            "Phosphorus deficiency stunts root development and delays crop maturity. "
            "High phosphorus deficiency above 60 percent indicates the need for DAP or SSP fertiliser application. "
            "Improving phosphorus levels in soil requires adding diammonium phosphate or single super phosphate. "
            "Acidic soils with pH below 6 fix phosphorus making it unavailable; liming improves phosphorus availability. "
            "Management practices for low phosphorus deficiency include applying rock phosphate, compost, and mycorrhizal inoculants. "
            "Crops like potato, sugarcane, and oilseeds respond well to phosphorus application. "
            "Phosphorus levels can be raised by incorporating organic matter and balanced fertilisation."
        ), "metadata": {"nutrient": "Phosphorus"}},
        {"source": "soil_guide", "content": (
            "Potassium is essential for crop quality, drought tolerance, and disease resistance. "
            "Potassium deficiency causes leaf scorching and poor grain filling. "
            "MOP muriate of potash is the standard corrective potassium fertiliser. "
            "Soils in peninsular India are often potassium deficient. "
            "To improve potassium levels, apply potassium sulphate or wood ash. "
            "Crops like banana, potato, and sugarcane are high potassium consumers requiring regular supplementation."
        ), "metadata": {"nutrient": "Potassium"}},
        {"source": "soil_guide", "content": (
            "Organic Carbon reflects soil organic matter and biological health. "
            "Low organic carbon below 0.5 percent indicates poor soil structure and fertility. "
            "Improving organic carbon requires green manuring, composting, farmyard manure application, "
            "and crop residue incorporation. "
            "High organic carbon improves water retention and nutrient availability. "
            "Minimum tillage and zero tillage practices preserve organic matter in the soil."
        ), "metadata": {"nutrient": "Organic Carbon"}},
        {"source": "soil_guide", "content": (
            "Zinc deficiency is the most widespread micronutrient problem in Indian soils, "
            "especially in rice-wheat cropping systems in Punjab, Haryana, and Uttar Pradesh. "
            "Symptoms include stunted growth and whitish-brown patches on leaves. "
            "Zinc sulphate at 25 kg per hectare corrects zinc deficiency. "
            "Alkaline and calcareous soils are more prone to zinc deficiency because zinc becomes unavailable at high pH. "
            "Chelated zinc fertilisers are effective for foliar spray correction."
        ), "metadata": {"nutrient": "Zinc"}},
        {"source": "soil_guide", "content": (
            "Iron deficiency causes interveinal chlorosis particularly in young leaves. "
            "Alkaline soils with pH above 7.5 and waterlogged soils often induce iron deficiency. "
            "Ferrous sulphate spray or chelated iron fertilisers are effective remedies. "
            "Paddy rice can suffer iron deficiency under upland conditions. "
            "Iron availability decreases in calcareous and sodic soils."
        ), "metadata": {"nutrient": "Iron"}},
        {"source": "soil_guide", "content": (
            "Soil pH determines nutrient availability and plant growth. "
            "Acidic soils with pH below 6.5 limit phosphorus uptake and may cause aluminium toxicity. "
            "Alkaline soils with pH above 7.5 reduce availability of micronutrients like zinc, iron, and manganese. "
            "Liming with calcium carbonate corrects soil acidity. "
            "Gypsum application improves sodic alkaline soils. "
            "Most crops thrive in slightly acidic to neutral soils with pH between 6.0 and 7.0."
        ), "metadata": {"topic": "pH"}},
        {"source": "soil_guide", "content": (
            "High soil salinity with EC above 4 dS per metre inhibits water and nutrient uptake. "
            "Salt-tolerant crops include barley, cotton, and sugarbeet for saline conditions. "
            "Reclaiming saline soils requires gypsum application, deep ploughing, and proper drainage systems. "
            "Punjab and Haryana have patches of saline alkaline usar soils needing special management. "
            "Leaching excess salts by flood irrigation followed by drainage is an effective reclamation method."
        ), "metadata": {"topic": "EC_Salinity"}},
        {"source": "soil_guide", "content": (
            "Black cotton soils called Vertisols have high clay content and are suitable for sorghum, wheat, cotton, and chickpea. "
            "Red soils are well-drained but low in nutrients and need regular fertilisation. "
            "Alluvial soils of the Indo-Gangetic plain are highly fertile and ideal for rice, wheat, and sugarcane. "
            "Laterite soils are leached and acidic but support tea, coffee, and cashew. "
            "Sandy soils are low in organic matter and nutrients and need frequent irrigation and fertilisation."
        ), "metadata": {"topic": "soil_types"}},
        {"source": "soil_guide", "content": (
            "Sulfur deficiency is increasing in Indian soils due to reduced use of sulfur-containing fertilisers. "
            "Oilseeds, pulses, and cruciferous vegetables have high sulfur requirements. "
            "Sulfur deficiency causes yellowing of young leaves. "
            "Gypsum, single super phosphate, and ammonium sulphate provide available sulfur to crops. "
            "Sulfur application improves oil content in mustard and groundnut."
        ), "metadata": {"nutrient": "Sulfur"}},
        {"source": "soil_guide", "content": (
            "Boron deficiency affects flowering and fruiting. "
            "Sunflower, groundnut, and vegetables like cauliflower and cabbage are sensitive to boron deficiency. "
            "Borax at 1 to 2 kg per hectare corrects boron deficiency. "
            "Sandy soils and high rainfall areas are prone to boron leaching. "
            "Foliar application of borax solution is a quick remedy for boron-deficient crops."
        ), "metadata": {"nutrient": "Boron"}},
        {"source": "soil_guide", "content": (
            "Manganese deficiency causes interveinal chlorosis in young leaves of oats, wheat, and soybeans. "
            "Waterlogged and alkaline soils aggravate manganese deficiency. "
            "Manganese sulphate at 10 kg per hectare applied to soil corrects the deficiency. "
            "Foliar spray of 0.5 percent manganese sulphate is recommended for quick correction."
        ), "metadata": {"nutrient": "Manganese"}},
        {"source": "soil_guide", "content": (
            "Copper deficiency occurs in sandy and peaty soils and in cereals grown on reclaimed soils. "
            "Wheat and oat crops are most susceptible to copper deficiency. "
            "Copper sulphate at 5 to 10 kg per hectare corrects copper deficiency. "
            "Excessive phosphorus can induce copper deficiency by reducing uptake."
        ), "metadata": {"nutrient": "Copper"}},
        {"source": "faq", "content": (
            "What crops grow best in nitrogen deficient soil? "
            "Leguminous crops such as chickpea, lentil, groundnut, soybean, and moong are ideal for nitrogen-deficient soils. "
            "These crops fix atmospheric nitrogen through root nodule bacteria and improve soil fertility. "
            "They are excellent nitrogen-fixing crops that enrich the soil for subsequent crops."
        ), "metadata": {"topic": "FAQ"}},
        {"source": "faq", "content": (
            "How to improve poor soil organic carbon? "
            "Apply farmyard manure FYM at 10 to 15 tonnes per hectare. "
            "Practice green manuring with dhaincha or sunn hemp before the main crop. "
            "Retain crop residues and incorporate them into the soil. "
            "Practice minimum tillage or zero tillage to preserve organic matter. "
            "Compost preparation from agricultural waste also raises organic carbon levels."
        ), "metadata": {"topic": "FAQ"}},
        {"source": "faq", "content": (
            "Which crops are suitable for saline and waterlogged soils? "
            "Salt-tolerant crops include barley, sugarbeet, cotton, sesbania, and dhaincha. "
            "Paddy rice is the most suitable crop for waterlogged areas. "
            "Avoid growing beans, peas, or fruit trees in high salinity zones. "
            "Sesbania and dhaincha are good choices for saline soil reclamation through green manuring."
        ), "metadata": {"topic": "FAQ"}},
        {"source": "faq", "content": (
            "How to reclaim and improve acidic soils? "
            "Apply agricultural lime calcium carbonate at 2 to 4 tonnes per hectare to raise pH. "
            "Dolomite lime provides both calcium and magnesium for acidic soils. "
            "Grow acid-tolerant crops like rice, tea, and finger millet on highly acidic soils. "
            "Regular organic matter additions buffer soil acidity over time."
        ), "metadata": {"topic": "FAQ"}},
        {"source": "faq", "content": (
            "What fertiliser schedule is recommended for wheat cultivation? "
            "Apply NPK at 120-60-40 kg per hectare for wheat. "
            "Split nitrogen application: half as basal dose and half as top dressing at tillering stage. "
            "Phosphorus and potassium are applied as full basal dose before sowing. "
            "Zinc sulphate at 25 kg per hectare should be applied where zinc deficiency exists."
        ), "metadata": {"topic": "FAQ"}},
        {"source": "faq", "content": (
            "What is the best crop rotation for soil health improvement? "
            "Rotate cereal crops with legumes to restore nitrogen and break pest cycles. "
            "Rice-wheat rotation in Punjab and Haryana depletes zinc and organic matter over time. "
            "Include oilseeds like mustard or groundnut in rotation to improve soil structure. "
            "Green manure crops like sesbania should be incorporated every 3 to 4 years to restore organic carbon."
        ), "metadata": {"topic": "FAQ"}},
    ]


def build_knowledge_base():
    state_crops    = pd.read_csv(os.path.join(DATA_DIR, "state_crops.csv"))
    district_crops = pd.read_csv(os.path.join(DATA_DIR, "india_district_crops.csv"))

    docs = []
    docs += gen_soil_interpretation_docs()           # highest quality – listed first
    docs += gen_district_crop_docs(district_crops)
    docs += gen_state_crop_docs(state_crops)

    for i, d in enumerate(docs):
        d["id"] = i

    contents = [d["content"] for d in docs]
    print(f"Total documents: {len(contents)}")

    # ── TF-IDF ────────────────────────────────────────────────────────────────
    tfidf = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=12000,
        sublinear_tf=True,
        stop_words="english",
        min_df=2,
        max_df=0.85,
    )
    X_tfidf = tfidf.fit_transform(contents)
    print(f"TF-IDF matrix: {X_tfidf.shape}")

    # ── LSA (TruncatedSVD) – semantic topic space ─────────────────────────────
    n_components = min(300, X_tfidf.shape[1] - 1, X_tfidf.shape[0] - 1)
    svd = TruncatedSVD(n_components=n_components, n_iter=7, random_state=42)
    X_lsa = svd.fit_transform(X_tfidf)
    X_lsa = normalize(X_lsa)      # unit-length → cosine = dot product (fast)

    var_explained = svd.explained_variance_ratio_.sum()
    print(f"LSA matrix: {X_lsa.shape}, variance explained: {var_explained:.3f}")

    # ── Persist ────────────────────────────────────────────────────────────────
    with open(os.path.join(EMB_DIR, "documents.json"), "w", encoding="utf-8") as f:
        json.dump(docs, f, ensure_ascii=False, indent=2)

    joblib.dump(tfidf,  os.path.join(EMB_DIR, "tfidf_vectoriser.pkl"))
    joblib.dump(svd,    os.path.join(EMB_DIR, "lsa_svd.pkl"))
    joblib.dump(X_lsa,  os.path.join(EMB_DIR, "lsa_matrix.pkl"))
    # Keep TF-IDF matrix for hybrid scoring
    joblib.dump(X_tfidf, os.path.join(EMB_DIR, "tfidf_matrix.pkl"))

    print(f"Saved {len(docs)} docs → embeddings/")
    return docs, X_lsa, tfidf, svd


if __name__ == "__main__":
    build_knowledge_base()
