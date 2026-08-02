"""
app.py – Soil Intelligence & Crop Advisory System (India)
Run: streamlit run app.py
"""
from __future__ import annotations

import os
import sys
import json
import math
import warnings
warnings.filterwarnings("ignore")

# Path fix so imports work when running from project root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
import pandas as pd
import numpy as np

# ── Page config (must be first Streamlit call) ──────────────────────────────
st.set_page_config(
    page_title="Soil Intelligence India",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
body, .stApp { background-color: #0f0f1a; color: #e0e0e0; }
.main { background-color: #0f0f1a; }
h1, h2, h3 { color: #e0e0e0; }
.metric-card {
    background: #1a1a2e; border-radius: 12px; padding: 1rem 1.2rem;
    border-left: 4px solid #3498db; margin-bottom: 0.6rem;
}
.metric-label { font-size: 0.78rem; color: #8899aa; text-transform: uppercase; letter-spacing: 0.05em; }
.metric-value { font-size: 1.4rem; font-weight: 700; color: #e0e0e0; }
.metric-sub   { font-size: 0.82rem; color: #6c8ebf; }
.crop-card {
    background: #1a1a2e; border-radius: 10px; padding: 1rem;
    margin-bottom: 0.6rem; border-left: 4px solid #2ecc71;
}
.nutrient-ok  { color: #27ae60; font-weight: 600; }
.nutrient-mid { color: #f39c12; font-weight: 600; }
.nutrient-bad { color: #e74c3c; font-weight: 600; }
.tag {
    display: inline-block; padding: 2px 8px; border-radius: 20px;
    font-size: 0.75rem; font-weight: 600; margin: 2px;
}
.tag-high { background: rgba(231,76,60,0.2); color: #e74c3c; }
.tag-mod  { background: rgba(243,156,18,0.2); color: #f39c12; }
.tag-low  { background: rgba(39,174,96,0.2); color: #27ae60; }
.sidebar-section { background: #141428; border-radius: 8px; padding: 10px; margin-bottom: 12px; }
.chat-user { background: #1a2744; border-radius: 10px; padding: 8px 12px; margin: 4px 0; }
.chat-bot  { background: #142214; border-radius: 10px; padding: 8px 12px; margin: 4px 0; }
</style>
""", unsafe_allow_html=True)

# ── Lazy imports ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_backend():
    from backend.geocoder import resolve_location, place_to_district
    from backend.soil_engine import generate_report, get_state_crops
    from rag.chatbot import ask as rag_ask
    return resolve_location, place_to_district, generate_report, get_state_crops, rag_ask

@st.cache_data(show_spinner=False)
def load_nutrient_df():
    return pd.read_csv("cleaned_data/nutrient_clean.csv")

@st.cache_data(show_spinner=False)
def load_district_lookup():
    return pd.read_csv("cleaned_data/district_lookup.csv")

@st.cache_data(show_spinner=False)
def get_state_list():
    df = load_nutrient_df()
    return sorted(df["State"].dropna().unique().tolist())

# ── Helpers ──────────────────────────────────────────────────────────────────
def nutrient_tag(status: str, pct: float | None) -> str:
    pct_str = f"{pct:.0f}%" if pct is not None else "N/A"
    cls = {"High Deficiency": "tag-high", "Moderate Deficiency": "tag-mod",
           "Sufficient": "tag-low"}.get(status, "tag-low")
    return f'<span class="tag {cls}">{pct_str}</span>'

def status_class(status: str) -> str:
    return {"High Deficiency": "nutrient-bad", "Moderate Deficiency": "nutrient-mid",
            "Sufficient": "nutrient-ok"}.get(status, "")

def card(label: str, value: str, sub: str = "", border: str = "#3498db") -> str:
    return f"""<div class="metric-card" style="border-left-color:{border}">
    <div class="metric-label">{label}</div>
    <div class="metric-value">{value}</div>
    <div class="metric-sub">{sub}</div>
    </div>"""

# ── Session state ─────────────────────────────────────────────────────────────
for key, default in [
    ("report",       None),
    ("chat_history", []),
    ("search_history", []),
    ("compare_list", []),
    ("geo_result",   None),
]:
    if key not in st.session_state:
        st.session_state[key] = default

# ── Load backend ──────────────────────────────────────────────────────────────
resolve_location, place_to_district, generate_report, get_state_crops, rag_ask = load_backend()

# ═══════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🌱 Soil Intelligence")
    st.markdown("---")

    input_mode = st.radio("Input method", ["📍 Coordinates", "🔤 Place Name"], horizontal=True)

    lat_val = lon_val = None
    place_val = None

    if input_mode == "📍 Coordinates":
        st.markdown('<div class="sidebar-section">', unsafe_allow_html=True)
        lat_val = st.number_input("Latitude", value=30.9675, format="%.6f",
                                  help="WGS84 latitude (e.g. 30.9675 for Ropar)")
        lon_val = st.number_input("Longitude", value=76.5230, format="%.6f",
                                  help="WGS84 longitude (e.g. 76.5230 for Ropar)")
        st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="sidebar-section">', unsafe_allow_html=True)
        place_val = st.text_input("Enter place name",
                                  placeholder="e.g. Ropar, Ludhiana, Rupnagar")
        st.markdown('</div>', unsafe_allow_html=True)

    if st.button("🔍 Analyse Soil", type="primary", use_container_width=True):
        with st.spinner("Resolving location…"):
            if input_mode == "📍 Coordinates":
                geo = resolve_location(lat_val, lon_val, None)
            else:
                if not place_val:
                    st.error("Please enter a place name.")
                    st.stop()
                geo = resolve_location(None, None, place_val)

        if "error" in geo:
            # Try disambiguation
            candidates = place_to_district(place_val or "", top_k=5)
            if candidates:
                st.warning("Multiple matches found. Select one:")
                options = [f"{c['district']}, {c['state']} ({c['confidence']} – {c['match_score']:.0f}%)"
                           for c in candidates]
                sel = st.selectbox("Disambiguate location", options)
                idx = options.index(sel)
                chosen = candidates[idx]
                geo = {
                    "district":   chosen["district"],
                    "state":      chosen["state"],
                    "lat":        chosen.get("lat"),
                    "lon":        chosen.get("lon"),
                    "confidence": chosen["confidence"],
                    "match_type": "fuzzy_name",
                    "distance_km": 0,
                }
            else:
                st.error(geo["error"])
                st.stop()

        with st.spinner("Generating soil report…"):
            report = generate_report(geo)

        st.session_state.report   = report
        st.session_state.geo_result = geo
        if "district" in report and "error" not in report:
            entry = f"{report['district']}, {report['state']}"
            hist  = st.session_state.search_history
            if entry not in hist:
                hist.insert(0, entry)
                st.session_state.search_history = hist[:10]
        st.rerun()

    # Search history
    if st.session_state.search_history:
        st.markdown("---")
        st.markdown("**🕐 Recent searches**")
        for entry in st.session_state.search_history[:5]:
            if st.button(entry, key=f"hist_{entry}", use_container_width=True):
                parts = entry.split(",")
                geo = resolve_location(None, None, parts[0].strip())
                if "error" not in geo:
                    st.session_state.report    = generate_report(geo)
                    st.session_state.geo_result = geo
                    st.rerun()

    st.markdown("---")
    st.caption("Data: ICAR Soil Health Card Survey | Shapefiles: Survey of India")


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN CONTENT
# ═══════════════════════════════════════════════════════════════════════════

if st.session_state.report is None:
    # Landing page
    st.markdown("""
    <div style="text-align:center; padding: 3rem 0;">
      <h1 style="font-size:2.8rem; color:#3498db;">🌾 Soil Intelligence & Crop Advisory</h1>
      <p style="font-size:1.15rem; color:#8899aa; max-width:600px; margin:auto;">
        Enter your location on the left to get a district-level soil health report,
        AI-powered crop recommendations, and interactive visualisations.
      </p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.info("🗺️ **Spatial Lookup**\nPoint-in-polygon district identification from India's boundary shapefile")
    with col2:
        st.success("🌱 **Soil Profiling**\n10 macro + micronutrient deficiency metrics per district with KNN imputation")
    with col3:
        st.warning("🤖 **AI Chatbot**\nRAG-powered Q&A using Qwen2.5 via Ollama (local, no internet needed)")

    # Global visualisations
    st.markdown("---")
    tab_heat, tab_crops, tab_soil, tab_map = st.tabs(
        ["🌡️ Nutrient Heatmap", "🌾 Top Crops", "🪨 Soil Types", "🗺️ Nutrient Map"])

    with tab_heat:
        states = ["All States"] + get_state_list()
        sel_s  = st.selectbox("Filter by state", states, key="heat_state")
        from visualizations.charts import nutrient_heatmap
        fig = nutrient_heatmap(sel_s)
        st.pyplot(fig, use_container_width=True)

    with tab_crops:
        states2 = ["All States"] + get_state_list()
        sel_s2  = st.selectbox("Filter by state", states2, key="crop_state")
        from visualizations.charts import top_crops_chart
        fig2 = top_crops_chart(sel_s2)
        st.pyplot(fig2, use_container_width=True)

    with tab_soil:
        states3 = ["All States"] + get_state_list()
        sel_s3  = st.selectbox("Filter by state", states3, key="soil_state")
        from visualizations.charts import soil_type_chart
        fig3 = soil_type_chart(sel_s3)
        st.pyplot(fig3, use_container_width=True)

    with tab_map:
        nut_options = {
            "Nitrogen":    "N_Deficiency_Pct",
            "Phosphorus":  "P_Deficiency_Pct",
            "Potassium":   "K_Deficiency_Pct",
            "Zinc":        "Zn_Deficiency_Pct",
            "Iron":        "Fe_Deficiency_Pct",
            "Organic Carbon": "OC_Deficiency_Pct",
        }
        sel_nut = st.selectbox("Select nutrient", list(nut_options.keys()))
        from visualizations.charts import state_nutrient_map
        fig_map = state_nutrient_map(nut_options[sel_nut])
        if fig_map:
            st.plotly_chart(fig_map, use_container_width=True)
        else:
            st.info("Install plotly: pip install plotly")

    st.stop()


# ═══════════════════════════════════════════════════════════════════════════
#  REPORT VIEW
# ═══════════════════════════════════════════════════════════════════════════
report = st.session_state.report

if "error" in report:
    st.error(f"⚠️ {report['error']}")
    st.stop()

# Header
conf_color = {"High": "#27ae60", "Moderate": "#f39c12", "Low": "#e74c3c"}.get(
    report.get("confidence", ""), "#95a5a6")

st.markdown(f"""
<h2 style="margin-bottom:0">
  🌍 {report['district']}, {report['state']}
  &nbsp;<span style="font-size:0.8rem; background:{conf_color}22; color:{conf_color};
  padding:3px 10px; border-radius:20px; border:1px solid {conf_color}44;">
  {report.get('confidence','')} Confidence</span>
</h2>
<p style="color:#8899aa; margin-top:4px">
  Match type: <b>{report.get('match_type','').replace('_',' ').title()}</b>
  {f" · Distance: {report.get('distance_km',''):.1f} km" if report.get('distance_km') else ""}
  &nbsp;|&nbsp; Soil: <b>{report.get('soil_type','')[:60]}</b>
  &nbsp;|&nbsp; pH: <b>{report.get('ph_dominant','')}</b>
  &nbsp;|&nbsp; EC: <b>{report.get('ec_status','')}</b>
</p>
""", unsafe_allow_html=True)

st.markdown("---")

# ── Tabs ──────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["🧪 Soil Report", "🌾 Crop Advisory", "🗺️ Map & Charts", "💬 AI Chatbot", "📊 Compare"])


# ── Tab 1: Soil Report ───────────────────────────────────────────────────
with tab1:
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(card("District", report["district"], report["state"]), unsafe_allow_html=True)
    with c2:
        st.markdown(card("Soil Type", report["soil_type"][:30] + ("…" if len(report["soil_type"]) > 30 else ""),
                         border="#9b59b6"), unsafe_allow_html=True)
    with c3:
        dc = report.get("data_confidence")
        dc_str = f"{dc:.2f}" if dc is not None else "N/A"
        st.markdown(card("Data Confidence", dc_str,
                         report.get("confidence_level", ""), border="#27ae60"),
                    unsafe_allow_html=True)
    with c4:
        ts = report.get("total_samples")
        ts_str = f"{int(ts):,}" if ts is not None else "N/A"
        st.markdown(card("Total Samples", ts_str, "across cycles", border="#e67e22"),
                    unsafe_allow_html=True)

    st.markdown("### 🔬 Nutrient Profile")

    nutrients = report.get("nutrients", {})

    # Macronutrients
    macro = ["Nitrogen", "Phosphorus", "Potassium", "Organic Carbon", "Sulfur"]
    micro = ["Iron", "Zinc", "Copper", "Boron", "Manganese"]

    col_m, col_mi = st.columns(2)

    with col_m:
        st.markdown("**Macronutrients**")
        for nut in macro:
            if nut in nutrients:
                info   = nutrients[nut]
                pct    = info.get("deficiency_pct")
                status = info.get("status", "Unknown")
                icon   = info.get("icon", "")
                cls    = status_class(status)
                pct_str = f"{pct:.1f}%" if pct is not None else "N/A"
                st.markdown(
                    f"{icon} **{nut}** — "
                    f'<span class="{cls}">{status} ({pct_str})</span>',
                    unsafe_allow_html=True)
                if pct is not None:
                    st.progress(min(pct / 100, 1.0))

    with col_mi:
        st.markdown("**Micronutrients**")
        for nut in micro:
            if nut in nutrients:
                info   = nutrients[nut]
                pct    = info.get("deficiency_pct")
                status = info.get("status", "Unknown")
                icon   = info.get("icon", "")
                cls    = status_class(status)
                pct_str = f"{pct:.1f}%" if pct is not None else "N/A"
                st.markdown(
                    f"{icon} **{nut}** — "
                    f'<span class="{cls}">{status} ({pct_str})</span>',
                    unsafe_allow_html=True)
                if pct is not None:
                    st.progress(min(pct / 100, 1.0))

    # Nutrient bar chart
    st.markdown("### 📊 Deficiency Chart")
    from visualizations.charts import nutrient_bar_chart
    fig_bar = nutrient_bar_chart(nutrients)
    st.pyplot(fig_bar, use_container_width=True)


# ── Tab 2: Crop Advisory ─────────────────────────────────────────────────
with tab2:
    st.markdown("### 🌾 ML-Based Crop Recommendations")

    crops = report.get("crop_recommendations", [])
    if crops:
        for i, crop in enumerate(crops):
            medal = ["🥇", "🥈", "🥉"][i] if i < 3 else "🌱"
            prob  = crop.get("probability")
            prob_str = f"{prob:.1f}%" if prob is not None else "State-level"
            st.markdown(f"""
            <div class="crop-card">
              <div style="font-size:1.2rem; font-weight:700">{medal} {crop['crop']}
                <span style="float:right; color:#2ecc71; font-size:1rem">{prob_str}</span>
              </div>
              <div style="color:#8899aa; font-size:0.85rem; margin-top:6px">{crop.get('explanation','')}</div>
            </div>""", unsafe_allow_html=True)

        from visualizations.charts import crop_probability_chart
        fig_crop = crop_probability_chart([c for c in crops if c.get("probability")])
        if [c for c in crops if c.get("probability")]:
            st.pyplot(fig_crop, use_container_width=True)
    else:
        st.info("No crop predictions available for this district.")

    # State-level reference crops
    state_crops = report.get("state_crops", [])
    if state_crops:
        st.markdown("---")
        st.markdown(f"**📋 All crops recorded in {report['state']}:**")
        # Display as pills
        pills = " ".join(
            f'<span class="tag tag-low">{c}</span>' for c in state_crops)
        st.markdown(pills, unsafe_allow_html=True)


# ── Tab 3: Maps & Charts ─────────────────────────────────────────────────
with tab3:
    lat = report.get("lat")
    lon = report.get("lon")

    if lat and lon:
        st.markdown("### 📍 District Location")
        from visualizations.charts import district_map
        map_html = district_map(float(lat), float(lon),
                                report["district"], report["state"])
        if map_html:
            st.components.v1.html(map_html, height=400)
        else:
            st.info("Install folium for interactive maps: pip install folium")
    else:
        st.warning("No coordinates available for map display.")

    st.markdown("---")
    st.markdown("### 🌡️ State-Wide Nutrient Heatmap")
    from visualizations.charts import nutrient_heatmap
    fig_heat = nutrient_heatmap(report["state"])
    st.pyplot(fig_heat, use_container_width=True)

    st.markdown("---")
    st.markdown("### 🌍 Nutrient Scatter Map")
    nut_options = {
        "Nitrogen":    "N_Deficiency_Pct",
        "Phosphorus":  "P_Deficiency_Pct",
        "Potassium":   "K_Deficiency_Pct",
        "Zinc":        "Zn_Deficiency_Pct",
        "Iron":        "Fe_Deficiency_Pct",
    }
    sel_nut = st.selectbox("Nutrient", list(nut_options.keys()), key="map_nut")
    from visualizations.charts import state_nutrient_map
    fig_smap = state_nutrient_map(nut_options[sel_nut])
    if fig_smap:
        st.plotly_chart(fig_smap, use_container_width=True)

    st.markdown("---")
    col_c1, col_c2 = st.columns(2)
    with col_c1:
        st.markdown("### 🌾 Crop Frequency")
        from visualizations.charts import top_crops_chart
        st.pyplot(top_crops_chart(report["state"]), use_container_width=True)
    with col_c2:
        st.markdown("### 🪨 Soil Types")
        from visualizations.charts import soil_type_chart
        st.pyplot(soil_type_chart(report["state"]), use_container_width=True)


# ── Tab 4: AI Chatbot ────────────────────────────────────────────────────
with tab4:
    st.markdown("### 💬 Agricultural AI Assistant")
    st.caption(
        "Powered by Qwen2.5:3b via Ollama (local). "
        "Install Ollama and run `ollama run qwen2.5:3b` to enable full AI responses."
    )

    # Chat history display
    for turn in st.session_state.chat_history:
        with st.chat_message("user"):
            st.write(turn["user"])
        with st.chat_message("assistant", avatar="🌱"):
            st.write(turn["assistant"])

    # Input
    user_q = st.chat_input("Ask anything about soil health, crops, or fertilisers…")

    if user_q:
        with st.chat_message("user"):
            st.write(user_q)

        with st.chat_message("assistant", avatar="🌱"):
            with st.spinner("Thinking…"):
                answer, docs = rag_ask(
                    user_q,
                    report=st.session_state.report,
                    history=st.session_state.chat_history,
                )
            st.write(answer)

            with st.expander("📚 Retrieved knowledge sources", expanded=False):
                for doc in docs[:3]:
                    st.markdown(f"**Source:** `{doc['source']}`")
                    st.caption(doc["content"][:300] + "…")
                    st.divider()

        st.session_state.chat_history.append({"user": user_q, "assistant": answer})


# ── Tab 5: Compare ───────────────────────────────────────────────────────
with tab5:
    st.markdown("### 📊 Multi-District Comparison")
    st.caption("Save the current report and compare with other locations.")

    current_label = f"{report['district']}, {report['state']}"

    if st.button("➕ Add current district to comparison"):
        existing = [r.get("district") for r in st.session_state.compare_list]
        if report["district"] not in existing:
            st.session_state.compare_list.append(report)
            st.success(f"Added {current_label}")
        else:
            st.info(f"{current_label} already in comparison list.")

    if st.session_state.compare_list:
        labels = [f"{r['district']}, {r['state']}" for r in st.session_state.compare_list]
        st.markdown(f"**In comparison:** {' · '.join(labels)}")

        if st.button("🗑️ Clear comparison"):
            st.session_state.compare_list = []
            st.rerun()

        if len(st.session_state.compare_list) >= 2:
            # Side-by-side nutrient table
            rows = []
            nut_keys = ["Nitrogen", "Phosphorus", "Potassium", "Organic Carbon",
                        "Sulfur", "Iron", "Zinc"]
            for rep in st.session_state.compare_list:
                row = {"District": rep["district"], "State": rep["state"],
                       "Soil": rep.get("soil_type", "")[:25]}
                for nut in nut_keys:
                    pct = rep.get("nutrients", {}).get(nut, {}).get("deficiency_pct")
                    row[nut] = f"{pct:.1f}%" if pct is not None else "N/A"
                rows.append(row)

            compare_df = pd.DataFrame(rows)
            st.dataframe(compare_df, use_container_width=True, hide_index=True)

            # Radar chart
            from visualizations.charts import district_comparison_radar
            fig_radar = district_comparison_radar(st.session_state.compare_list)
            if fig_radar:
                st.plotly_chart(fig_radar, use_container_width=True)
            else:
                st.info("Install plotly for radar chart.")
        else:
            st.info("Add at least 2 districts to see the comparison.")
    else:
        st.info("Click 'Add current district' after searching a location.")
