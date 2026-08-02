"""
visualizations/charts.py
All chart/map generation functions for the Streamlit dashboard.
Uses matplotlib, seaborn, and plotly (express + graph_objects).
Folium used for interactive maps.
"""
from __future__ import annotations

import os
import sys
import math
import json
from typing import Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

# Plotly
try:
    import plotly.graph_objects as go
    import plotly.express as px
    _HAS_PLOTLY = True
except ImportError:
    _HAS_PLOTLY = False

# Folium
try:
    import folium
    _HAS_FOLIUM = True
except ImportError:
    _HAS_FOLIUM = False

CLEANED_DIR = os.path.join(os.path.dirname(__file__), "..", "cleaned_data")
DATA_DIR    = os.path.join(os.path.dirname(__file__), "..", "data")

# Colour palette
NUTRIENT_COLORS = {
    "Sufficient":          "#27ae60",
    "Moderate Deficiency": "#f39c12",
    "High Deficiency":     "#e74c3c",
    "Unknown":             "#95a5a6",
}


# ---------------------------------------------------------------------------
# Nutrient bar chart
# ---------------------------------------------------------------------------

def nutrient_bar_chart(nutrients: Dict) -> "plt.Figure":
    """
    Horizontal bar chart showing deficiency % for each nutrient.
    Returns a matplotlib Figure.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor("#1e1e2e")
    ax.set_facecolor("#1e1e2e")

    names = []
    values = []
    colors = []

    for nut, info in nutrients.items():
        pct = info.get("deficiency_pct")
        if pct is None:
            continue
        names.append(nut)
        values.append(pct)
        status = info.get("status", "Unknown")
        colors.append(NUTRIENT_COLORS.get(status, "#95a5a6"))

    if not names:
        ax.text(0.5, 0.5, "No nutrient data", ha="center", va="center",
                color="white", fontsize=14, transform=ax.transAxes)
        return fig

    y_pos = range(len(names))
    bars  = ax.barh(list(y_pos), values, color=colors, edgecolor="none", height=0.6)

    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%", va="center", color="white", fontsize=9)

    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(names, color="white", fontsize=10)
    ax.set_xlabel("Deficiency (%)", color="white")
    ax.set_title("Soil Nutrient Deficiency Profile", color="white", fontsize=13, fontweight="bold")
    ax.tick_params(colors="white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")
    ax.set_xlim(0, 105)
    ax.axvline(30, color="#f39c12", linestyle="--", linewidth=0.8, alpha=0.6, label="Moderate threshold")
    ax.axvline(60, color="#e74c3c", linestyle="--", linewidth=0.8, alpha=0.6, label="High threshold")
    ax.legend(loc="lower right", fontsize=8, facecolor="#2e2e3e", labelcolor="white")

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Crop probability radar / bar
# ---------------------------------------------------------------------------

def crop_probability_chart(crops: List[Dict]) -> "plt.Figure":
    fig, ax = plt.subplots(figsize=(6, 3.5))
    fig.patch.set_facecolor("#1e1e2e")
    ax.set_facecolor("#1e1e2e")

    names = [c["crop"] for c in crops if c.get("probability") is not None]
    probs = [c["probability"] for c in crops if c.get("probability") is not None]

    if not names:
        ax.text(0.5, 0.5, "No predictions available", ha="center", va="center",
                color="white", fontsize=12, transform=ax.transAxes)
        return fig

    palette = ["#3498db", "#2ecc71", "#e67e22"]
    bars    = ax.barh(names[::-1], probs[::-1], color=palette[:len(names)],
                      edgecolor="none", height=0.5)

    for bar, prob in zip(bars, probs[::-1]):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{prob:.1f}%", va="center", color="white", fontsize=10, fontweight="bold")

    ax.set_xlim(0, 110)
    ax.set_xlabel("Model Confidence (%)", color="white")
    ax.set_title("Top Crop Recommendations", color="white", fontsize=12, fontweight="bold")
    ax.tick_params(colors="white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# District map (Folium)
# ---------------------------------------------------------------------------

def district_map(lat: float, lon: float, district: str, state: str,
                 zoom: int = 8) -> Optional[str]:
    """Returns Folium map HTML string centred on the district."""
    if not _HAS_FOLIUM:
        return None

    m = folium.Map(location=[lat, lon], zoom_start=zoom,
                   tiles="CartoDB dark_matter")

    folium.CircleMarker(
        location=[lat, lon],
        radius=12,
        color="#3498db",
        fill=True,
        fill_color="#3498db",
        fill_opacity=0.8,
        tooltip=f"{district}, {state}",
        popup=folium.Popup(f"<b>{district}</b><br>{state}", max_width=200),
    ).add_to(m)

    # Add a pulsing icon
    folium.Marker(
        location=[lat, lon],
        icon=folium.Icon(color="blue", icon="leaf", prefix="fa"),
        tooltip=f"📍 {district}, {state}",
    ).add_to(m)

    return m._repr_html_()


# ---------------------------------------------------------------------------
# State-wide nutrient heatmap
# ---------------------------------------------------------------------------

def nutrient_heatmap(state_filter: Optional[str] = None) -> "plt.Figure":
    """
    Heatmap of nutrient deficiency % across all (or filtered) districts.
    """
    df = pd.read_csv(os.path.join(CLEANED_DIR, "nutrient_clean.csv"))

    if state_filter and state_filter != "All States":
        df = df[df["State"].str.strip().str.title() == state_filter.strip().title()]

    nut_cols = [
        "N_Deficiency_Pct", "P_Deficiency_Pct", "K_Deficiency_Pct",
        "OC_Deficiency_Pct", "S_Deficiency_Pct",
        "Fe_Deficiency_Pct", "Zn_Deficiency_Pct",
        "Cu_Deficiency_Pct", "B_Deficiency_Pct", "Mn_Deficiency_Pct",
    ]
    present = [c for c in nut_cols if c in df.columns]
    labels  = [c.replace("_Deficiency_Pct", "") for c in present]

    data = df[present].apply(pd.to_numeric, errors="coerce").dropna(how="all")

    fig, ax = plt.subplots(figsize=(12, max(4, len(data) * 0.15 + 2)))
    fig.patch.set_facecolor("#1e1e2e")
    ax.set_facecolor("#1e1e2e")

    # Aggregate by state for clarity if too many districts
    if len(data) > 40:
        data = df.groupby("State")[present].mean().reset_index()
        y_labels = data["State"].tolist()
        heat_data = data[present].values
    else:
        y_labels  = df.loc[data.index, "District"].tolist()
        heat_data = data.values

    sns.heatmap(
        heat_data,
        ax=ax,
        xticklabels=labels,
        yticklabels=y_labels if len(y_labels) <= 35 else False,
        cmap="RdYlGn_r",
        vmin=0, vmax=100,
        linewidths=0.3,
        linecolor="#2e2e3e",
        cbar_kws={"label": "Deficiency %"},
    )

    ax.set_title(
        f"Nutrient Deficiency Heatmap – {'All States' if not state_filter else state_filter}",
        color="white", fontsize=13, fontweight="bold", pad=10,
    )
    ax.tick_params(colors="white", labelsize=7)
    ax.set_xticklabels(labels, color="white", rotation=30, ha="right", fontsize=9)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# State-wise soil type distribution
# ---------------------------------------------------------------------------

def soil_type_chart(state_filter: Optional[str] = None) -> "plt.Figure":
    df = pd.read_csv(os.path.join(CLEANED_DIR, "nutrient_clean.csv"))

    if state_filter and state_filter != "All States":
        df = df[df["State"].str.strip().str.title() == state_filter]

    if "Soil_Type" not in df.columns:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No soil type data", ha="center", va="center")
        return fig

    # Explode multi-soil rows
    all_soils = []
    for val in df["Soil_Type"].dropna():
        for s in str(val).replace(",", ";").split(";"):
            s = s.strip()
            if s:
                all_soils.append(s)

    soil_counts = pd.Series(all_soils).value_counts().head(12)

    fig, ax = plt.subplots(figsize=(8, 4))
    fig.patch.set_facecolor("#1e1e2e")
    ax.set_facecolor("#1e1e2e")

    colors = plt.cm.tab20.colors[:len(soil_counts)]
    ax.barh(soil_counts.index[::-1], soil_counts.values[::-1], color=colors[::-1], edgecolor="none")
    ax.set_xlabel("Number of Districts", color="white")
    ax.set_title("Top Soil Types by District Count", color="white", fontsize=12, fontweight="bold")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Top crops chart
# ---------------------------------------------------------------------------

def top_crops_chart(state_filter: Optional[str] = None, top_n: int = 15) -> "plt.Figure":
    df = pd.read_csv(os.path.join(DATA_DIR, "india_district_crops.csv"))

    if state_filter and state_filter != "All States":
        df = df[df["State/UT"].str.strip().str.title() == state_filter]

    all_crops = []
    for row in df["Crops"].dropna():
        for c in str(row).split(","):
            c = c.strip()
            if c:
                all_crops.append(c)

    counts = pd.Series(all_crops).value_counts().head(top_n)

    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor("#1e1e2e")
    ax.set_facecolor("#1e1e2e")

    colors = ["#3498db"] * len(counts)
    ax.barh(counts.index[::-1], counts.values[::-1], color=colors, edgecolor="none")
    ax.set_xlabel("Number of Districts", color="white")
    ax.set_title(f"Most Common Crops – {'All States' if not state_filter else state_filter}",
                 color="white", fontsize=12, fontweight="bold")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Multi-district nutrient comparison (Plotly)
# ---------------------------------------------------------------------------

def district_comparison_radar(reports: List[Dict]) -> Optional[object]:
    """Plotly radar chart comparing nutrient profiles of multiple districts."""
    if not _HAS_PLOTLY or not reports:
        return None

    nutrients = ["N", "P", "K", "OC", "S", "Fe", "Zn", "Cu", "B", "Mn"]
    keys      = [f"{n}_Deficiency_Pct" for n in nutrients]

    fig = go.Figure()

    for rep in reports:
        raw = rep.get("raw_profile", {})
        vals = [float(raw.get(k, 0) or 0) for k in keys]
        vals.append(vals[0])  # close the shape

        fig.add_trace(go.Scatterpolar(
            r=vals,
            theta=nutrients + [nutrients[0]],
            fill="toself",
            name=rep.get("district", ""),
            opacity=0.6,
        ))

    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
        title="District Nutrient Comparison",
        paper_bgcolor="#1e1e2e",
        plot_bgcolor="#1e1e2e",
        font_color="white",
        showlegend=True,
    )
    return fig


# ---------------------------------------------------------------------------
# Plotly choropleth (state-level averages)
# ---------------------------------------------------------------------------

def state_nutrient_map(nutrient_col: str = "N_Deficiency_Pct") -> Optional[object]:
    """Simple scatter map (plotly) of state-level nutrient averages."""
    if not _HAS_PLOTLY:
        return None

    df = pd.read_csv(os.path.join(CLEANED_DIR, "nutrient_clean.csv"))
    hq = pd.read_csv(os.path.join(CLEANED_DIR, "district_lookup.csv"))

    merged = df.merge(
        hq[["district", "state", "hq_lat", "hq_lon"]].rename(
            columns={"district": "District", "state": "State"}),
        on=["District", "State"], how="left",
    )
    merged = merged.dropna(subset=["hq_lat", "hq_lon", nutrient_col])
    merged["hq_lat"] = pd.to_numeric(merged["hq_lat"], errors="coerce")
    merged["hq_lon"] = pd.to_numeric(merged["hq_lon"], errors="coerce")
    merged[nutrient_col] = pd.to_numeric(merged[nutrient_col], errors="coerce")
    merged = merged.dropna(subset=["hq_lat", "hq_lon", nutrient_col])

    label = nutrient_col.replace("_Deficiency_Pct", "") + " Deficiency %"

    fig = px.scatter_mapbox(
        merged,
        lat="hq_lat", lon="hq_lon",
        color=nutrient_col,
        size=nutrient_col,
        size_max=15,
        hover_name="District",
        hover_data={"State": True, nutrient_col: ":.1f"},
        color_continuous_scale="RdYlGn_r",
        range_color=[0, 100],
        zoom=4,
        center={"lat": 22, "lon": 80},
        mapbox_style="carto-darkmatter",
        title=f"{label} – District Level",
        height=500,
    )
    fig.update_layout(
        paper_bgcolor="#1e1e2e",
        font_color="white",
        margin=dict(l=0, r=0, t=40, b=0),
    )
    return fig
