"""
rag/chatbot.py  – v2
Semantic RAG pipeline using LSA (TF-IDF + TruncatedSVD).

Issue 5 fix: replaced TF-IDF cosine similarity with LSA latent-semantic space,
giving semantic retrieval that captures meaning even when exact words differ.

e.g.  "How can phosphorus levels be improved?"
      matches "Management practices for low phosphorus deficiency"
      because both map to the same latent topics.

Ollama / Qwen2.5:3b is called for generation; graceful fallback if offline.
"""
from __future__ import annotations

import os, sys, json, math
from typing import List, Dict, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import joblib
from sklearn.preprocessing import normalize

EMB_DIR = os.path.join(os.path.dirname(__file__), "..", "embeddings")

OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL    = "qwen2.5:3b"

# ─────────────────────────────────────────────────────────────────────────────
# Lazy loaders
# ─────────────────────────────────────────────────────────────────────────────
_documents: Optional[List[Dict]]  = None
_tfidf      = None
_svd        = None
_lsa_matrix = None   # (n_docs, n_components) unit-normalised


def _load_kb():
    global _documents, _tfidf, _svd, _lsa_matrix
    if _documents is not None:
        return

    doc_path = os.path.join(EMB_DIR, "documents.json")
    if not os.path.exists(doc_path):
        raise FileNotFoundError("Run: python rag/build_kb.py")

    with open(doc_path, encoding="utf-8") as f:
        _documents = json.load(f)

    _tfidf      = joblib.load(os.path.join(EMB_DIR, "tfidf_vectoriser.pkl"))
    _svd        = joblib.load(os.path.join(EMB_DIR, "lsa_svd.pkl"))
    _lsa_matrix = joblib.load(os.path.join(EMB_DIR, "lsa_matrix.pkl"))


# ─────────────────────────────────────────────────────────────────────────────
# Semantic retrieval (LSA)
# ─────────────────────────────────────────────────────────────────────────────

def retrieve(query: str, top_k: int = 5,
             district: str = "", state: str = "") -> List[Dict]:
    """
    Retrieve top_k documents using LSA semantic similarity.

    1. Transform query → TF-IDF → LSA latent vector (unit-normalised)
    2. Dot product with document LSA matrix = cosine similarity
    3. Geo-boost documents mentioning the user's district/state
    4. Source-type boost: soil_guide and faq documents get a relevance bonus
       when the query is about soil management, nutrients, or crops
    """
    _load_kb()

    # Query → LSA vector
    q_tfidf = _tfidf.transform([query.lower()])
    q_lsa   = _svd.transform(q_tfidf)
    q_lsa   = normalize(q_lsa)   # unit vector

    # Cosine similarity = dot product (both unit-normalised)
    scores = (_lsa_matrix @ q_lsa.T).ravel()

    # Source-type boost for domain-specific queries
    query_lower = query.lower()
    is_agri_query = any(w in query_lower for w in [
        "soil", "nutrient", "deficien", "crop", "fertil", "ph", "nitrogen",
        "phosphor", "potassium", "zinc", "iron", "organic", "salin", "improve",
        "manag", "reclaim", "grow", "cultivat", "harvest",
    ])
    if is_agri_query:
        for i, doc in enumerate(_documents):
            if doc["source"] in ("soil_guide", "faq"):
                scores[i] *= 1.35

    # Geo-boost
    if district or state:
        district_l = district.lower()
        state_l    = state.lower()
        for i, doc in enumerate(_documents):
            content_l = doc["content"].lower()
            if district_l and district_l in content_l:
                scores[i] *= 1.5
            elif state_l and state_l in content_l:
                scores[i] *= 1.2

    top_idx = np.argsort(scores)[::-1][:top_k]

    results = []
    for idx in top_idx:
        if scores[idx] > 0.02:
            results.append({**_documents[idx], "score": float(scores[idx])})

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Report → natural language context
# ─────────────────────────────────────────────────────────────────────────────

def add_report_to_context(report: Dict) -> str:
    if "error" in report:
        return ""
    lines = [
        f"Soil report for {report.get('district','')}, {report.get('state','')}:",
        f"Soil type: {report.get('soil_type','')}.",
        f"pH: {report.get('ph_dominant','')}. EC: {report.get('ec_status','')}.",
    ]
    for nut, info in report.get("nutrients", {}).items():
        pct    = info.get("deficiency_pct")
        status = info.get("status", "")
        if pct is not None:
            lines.append(f"{nut} deficiency: {pct:.1f}% ({status}).")
    crops = report.get("crop_recommendations", [])
    if crops:
        lines.append(
            "Recommended crops: "
            + ", ".join(
                f"{c['crop']} ({c['probability']:.0f}%)" if c.get("probability") else c["crop"]
                for c in crops
            ) + "."
        )
    return " ".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# Ollama
# ─────────────────────────────────────────────────────────────────────────────

def _ollama_available() -> bool:
    try:
        import urllib.request
        req = urllib.request.urlopen(f"{OLLAMA_BASE_URL}/api/tags", timeout=2)
        return req.status == 200
    except Exception:
        return False


def _call_ollama(prompt: str, system: str = "") -> str:
    import urllib.request
    payload = json.dumps({
        "model":   OLLAMA_MODEL,
        "prompt":  prompt,
        "system":  system,
        "stream":  False,
        "options": {"temperature": 0.2, "top_p": 0.9, "num_predict": 512},
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{OLLAMA_BASE_URL}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read())
    return data.get("response", "").strip()


SYSTEM_PROMPT = """You are an expert agricultural soil scientist for India.
Answer ONLY using the provided context documents.
If the context does not contain sufficient information, respond with exactly:
"I could not find sufficient information in the available agricultural knowledge base to answer this reliably."
Be concise, practical, and never invent statistics or recommendations not in the context."""


# ─────────────────────────────────────────────────────────────────────────────
# Main RAG pipeline
# ─────────────────────────────────────────────────────────────────────────────

def ask(question: str, report: Optional[Dict] = None,
        history: Optional[List[Dict]] = None,
        top_k: int = 5) -> Tuple[str, List[Dict]]:
    """Full RAG pipeline. Returns (answer, retrieved_docs)."""
    district = report.get("district", "") if report else ""
    state    = report.get("state",    "") if report else ""

    docs = retrieve(question, top_k=top_k, district=district, state=state)

    # Build context
    context_parts = []
    if report:
        rc = add_report_to_context(report)
        if rc:
            context_parts.append(f"[Current Soil Report]\n{rc}")
    for i, doc in enumerate(docs):
        context_parts.append(f"[Document {i+1} – {doc['source']}]\n{doc['content']}")
    context = "\n\n".join(context_parts)

    # Chat history (last 4 turns)
    history_text = ""
    if history:
        for turn in history[-4:]:
            history_text += f"\nUser: {turn['user']}\nAssistant: {turn['assistant']}\n"

    prompt = (
        f"Context:\n{context}\n"
        f"{history_text}\n"
        f"Question: {question}\n\n"
        f"Answer (based only on the context above):"
    )

    if _ollama_available():
        try:
            answer = _call_ollama(prompt, system=SYSTEM_PROMPT)
        except Exception as e:
            answer = _fallback_answer(question, docs, report)
            answer += f"\n\n*(Ollama error: {e})*"
    else:
        answer = _fallback_answer(question, docs, report)

    return answer, docs


def _fallback_answer(question: str, docs: List[Dict], report: Optional[Dict]) -> str:
    if not docs:
        return (
            "I could not find sufficient information in the available agricultural "
            "knowledge base to answer this reliably."
        )
    top = docs[0]["content"]
    note = (
        "\n\n*(Ollama / Qwen2.5 is not running. "
        "Install Ollama and run `ollama run qwen2.5:3b` for full AI responses. "
        "Showing best semantically-matched knowledge below.)*"
    )
    return f"{top}{note}"
