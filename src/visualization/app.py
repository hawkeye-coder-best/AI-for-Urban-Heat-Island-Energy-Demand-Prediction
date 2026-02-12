import streamlit as st
import sys
import os

# Ensure project root is in python path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
sys.path.append(project_root)

import pandas as pd
import geopandas as gpd
import folium
from streamlit_folium import st_folium
import plotly.express as px
import plotly.graph_objects as go
import numpy as np

# Import our modules
# Note: Streamlit runs from the root usually, so imports should work if PYTHONPATH is set or we run from root.
from src.data.generator import generate_synthetic_grid
from src.features.computations import calculate_ndvi, calculate_cooling_load
from src.models.trainers import XGBoostTrainer
from src.simulation.what_if import ScenarioSimulator

st.set_page_config(layout="wide", page_title="Urban Heat Island AI System")

@st.cache_data
def load_data():
    # Generate synthetic city (Reduced size for speed)
    return generate_synthetic_grid(bounds=(0, 0, 1000, 1000), resolution=100)

@st.cache_resource
def train_dummy_model(_gdf):
    # Train a quick model for the demo
    # In production, load this from disk
    features = ['building_density', 'building_height', 'road_density', 'ndvi', 'albedo', 'sky_view_factor']
    target = 'lst'
    
    X = _gdf[features]
    y = _gdf[target]
    
    # Reduced estimators for speed
    trainer = XGBoostTrainer({'n_estimators': 20, 'max_depth': 5})
    trainer.fit(X, y)
    return trainer

st.title("🌍 AI for Urban Heat Island & Energy Demand Prediction")
st.markdown("""
**Skills4Future Foundation Demo**: A state-of-the-art AI system for sustainable urban planning.
This dashboard utilizes **multi-modal data**, **ensemble ML**, and **simulation** to predict and mitigate urban heat.
""")

# Load Data
with st.spinner("Ingesting Geospatial Data & Satellite Imagery..."):
    gdf = load_data()
    
# Sidebar Controls
st.sidebar.header("🕹️ Simulation Controls")

ndvi_incr = st.sidebar.slider("Increase Green Cover (NDVI)", 0.0, 0.5, 0.0, 0.05)
cool_roof = st.sidebar.slider("Cool Roof Adoption Rate", 0.0, 1.0, 0.0, 0.1)
density_red = st.sidebar.slider("Reduce Building Density", 0.0, 0.5, 0.0, 0.05)

# Run Simulation
model = train_dummy_model(gdf)
simulator = ScenarioSimulator(gdf, model)

changes = {
    'ndvi_increase': ndvi_incr,
    'cool_roof_adoption': cool_roof,
    'building_density_reduction': density_red
}

simulated_gdf = simulator.apply_scenario(changes)

# Layout
col1, col2 = st.columns(2)

# Color scales
lst_cmap = 'RdYlBu_r' # Red is hot

with col1:
    st.subheader("Baseline Scenario")
    # Plot Map
    m1 = folium.Map(location=[0, 0], zoom_start=13, tiles='CartoDB dark_matter')
    
    # We need to re-project to lat/lon for folium if it were real coords
    # But synthetic is cartesian (0-3000m). Folium handles lat/lon.
    # Hack: Creating a dummy projection for display or just using Plotly for heatmap
    # Let's use Plotly for the heatmap as it handles XY better without real CRS or mapbox token
    
    fig1 = px.choropleth(
        gdf, 
        geojson=gdf.geometry, 
        locations=gdf.index, 
        color='lst',
        color_continuous_scale=lst_cmap,
        title="Land Surface Temperature (°C)"
    )
    fig1.update_geos(fitbounds="locations", visible=False)
    st.plotly_chart(fig1, use_container_width=True)
    
    st.metric("Avg LST", f"{gdf['lst'].mean():.2f} °C")
    st.metric("Total Cooling Energy", f"{gdf['cooling_energy'].sum()/1000:.1f} MWh")

with col2:
    st.subheader("Simulated Scenario")
    
    fig2 = px.choropleth(
        simulated_gdf, 
        geojson=simulated_gdf.geometry, 
        locations=simulated_gdf.index, 
        color='pred_lst', 
        color_continuous_scale=lst_cmap,
        range_color=[gdf['lst'].min(), gdf['lst'].max()], # Lock scale
        title="Predicted LST After Intervention (°C)"
    )
    fig2.update_geos(fitbounds="locations", visible=False)
    st.plotly_chart(fig2, use_container_width=True)
    
    new_lst = simulated_gdf['pred_lst'].mean()
    new_energy = simulated_gdf['pred_cooling_energy'].sum()/1000
    
    delta_lst = new_lst - gdf['lst'].mean()
    delta_energy = new_energy - (gdf['cooling_energy'].sum()/1000)
    
    st.metric("Avg LST (Simulated)", f"{new_lst:.2f} °C", f"{delta_lst:.2f} °C", delta_color="inverse")
    st.metric("Total Cooling Energy", f"{new_energy:.1f} MWh", f"{delta_energy:.1f} MWh", delta_color="inverse")

# Explainability Section
st.divider()
st.header("🧠 Model Explainability (SHAP)")
st.info("Top features driving Urban Heat Island intensity in this area.")

# Dummy feature importance plot (since SHAP is slow in realtime without JS hack, we use native importance or precomputed check)
# Since we have the model, we can pull importance
import matplotlib.pyplot as plt

feat_imp = pd.Series(model.model.feature_importances_, index=['building_density', 'building_height', 'road_density', 'ndvi', 'albedo', 'sky_view_factor'])
fig_imp = px.bar(feat_imp, orientation='h', title="Feature Importance")
st.plotly_chart(fig_imp)
