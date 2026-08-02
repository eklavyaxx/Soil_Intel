#!/usr/bin/env bash
# setup_and_run.sh
# One-shot setup: install dependencies, preprocess data, train model, launch app.
# Usage: bash setup_and_run.sh

set -e
echo ""
echo "╔══════════════════════════════════════════════════════╗"
echo "║   Soil Intelligence & Crop Advisory System – India  ║"
echo "╚══════════════════════════════════════════════════════╝"
echo ""

# ── 1. Python version check ──────────────────────────────────────────────────
python3 --version
echo "✅ Python OK"

# ── 2. Install dependencies ──────────────────────────────────────────────────
echo ""
echo "📦 Installing dependencies…"
pip install -r requirements.txt -q

# ── 3. (Optional) Install Ollama + pull Qwen2.5 ─────────────────────────────
echo ""
echo "🤖 Checking Ollama…"
if ! command -v ollama &>/dev/null; then
  echo "  Ollama not found. Installing…"
  curl -fsSL https://ollama.com/install.sh | sh
else
  echo "  Ollama already installed."
fi

echo "  Pulling qwen2.5:3b model (this may take a few minutes on first run)…"
ollama pull qwen2.5:3b || echo "  ⚠️  Could not pull model – start ollama and run: ollama pull qwen2.5:3b"

# Start ollama server in background if not running
pgrep -x ollama >/dev/null || (ollama serve &>/dev/null & echo "  Ollama server started.")

# ── 4. Preprocessing ─────────────────────────────────────────────────────────
echo ""
echo "🗺️  Preprocessing shapefiles…"
python3 preprocessing/clean_shapefiles.py

echo ""
echo "🔬 Processing nutrient data…"
python3 preprocessing/process_nutrients.py

# ── 5. Model training ────────────────────────────────────────────────────────
echo ""
echo "🌾 Training crop recommendation model…"
python3 training/train_crop_model.py

# ── 6. RAG knowledge base ────────────────────────────────────────────────────
echo ""
echo "📚 Building RAG knowledge base…"
python3 rag/build_kb.py

# ── 7. Launch Streamlit ──────────────────────────────────────────────────────
echo ""
echo "🚀 Launching Streamlit app…"
echo "   Open your browser at: http://localhost:8501"
echo ""
streamlit run app.py --server.port 8501
