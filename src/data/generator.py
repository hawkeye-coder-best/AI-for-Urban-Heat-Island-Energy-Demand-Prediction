import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Polygon, Point
from typing import Tuple, Dict
import random

def generate_synthetic_grid(
    bounds: Tuple[float, float, float, float] = (0, 0, 5000, 5000),
    resolution: int = 100,
    random_seed: int = 42
) -> gpd.GeoDataFrame:
    """
    Generates a synthetic 100m x 100m grid GeoDataFrame with correlated urban features.
    Simulates data expected from Landsat 8/9, OpenStreetMap, and weather stations.
    
    Args:
        bounds: (minx, miny, maxx, maxy) in meters.
        resolution: Grid cell size in meters.
        random_seed: Seed for reproducibility.
        
    Returns:
        GeoDataFrame with columns: geometry, building_height, building_density, 
        road_density, ndvi, albedo, lst, energy_demand.
    """
    np.random.seed(random_seed)
    
    # Create grid
    minx, miny, maxx, maxy = bounds
    cols = list(np.arange(minx, maxx, resolution))
    rows = list(np.arange(miny, maxy, resolution))
    
    polygons = []
    for x in cols:
        for y in rows:
            polygons.append(Polygon([(x, y), (x + resolution, y), (x + resolution, y + resolution), (x, y + resolution)]))
            
    gdf = gpd.GeoDataFrame({'geometry': polygons})
    n_samples = len(gdf)
    
    # 1. Generate Urban Morphology (Correlated noise)
    # We use a simple center-based gradient to simulate an urban core
    cx, cy = (minx + maxx) / 2, (miny + maxy) / 2
    gdf['centroid'] = gdf.geometry.centroid
    gdf['dist_to_center'] = gdf.centroid.apply(lambda p: np.sqrt((p.x - cx)**2 + (p.y - cy)**2))
    max_dist = np.sqrt((maxx - minx)**2 + (maxy - miny)**2) / 2
    
    # Building Density: Higher at center (0.8-1.0), lower at edges (0.1-0.3)
    # Adding some noise
    base_density = 1 - (gdf['dist_to_center'] / max_dist)
    gdf['building_density'] = np.clip(base_density + np.random.normal(0, 0.1, n_samples), 0.05, 0.95)
    
    # Building Height: Correlated with density
    # Urban core: 20-50m, Outskirts: 3-10m
    gdf['building_height'] = gdf['building_density'] * 50 * np.random.uniform(0.8, 1.2, n_samples)
    gdf['building_height'] = np.clip(gdf['building_height'], 3, 100)
    
    # Road Density: Correlated with building density
    gdf['road_density'] = np.clip(gdf['building_density'] * 0.8 + np.random.normal(0, 0.1, n_samples), 0, 1)
    
    # Sky View Factor (SVF): Inverse to height and density
    # Simplified approximation: SVF = 1 - (density * height_factor)
    gdf['sky_view_factor'] = np.clip(1 - (gdf['building_density'] * (gdf['building_height'] / 50)), 0.1, 0.99)
    
    # 2. Generate Environmental Features
    
    # NDVI (Vegetation): Inverse to building density & roads
    gdf['ndvi'] = np.clip(1 - gdf['building_density'] - np.random.normal(0, 0.1, n_samples), -0.1, 0.8)
    
    # Albedo: Concrete/Asphalt (low) vs Green (med) vs Cool Roofs (high)
    # Base albedo 0.15 (urban), 0.25 (veg)
    gdf['albedo'] = 0.15 + (gdf['ndvi'] * 0.1) + np.random.normal(0, 0.02, n_samples)
    
    # 3. Generate Target Variables (LST and Energy)
    
    # Land Surface Temperature (LST) - Synthetic Physics-based relation
    # LST increases with building density, decreases with NDVI and SVF (canyon effect trapping heat? actually SVF promotes cooling at night, but day LST is complex. We'll simplify: High density = Hot)
    # Base temp 25C
    # + 10 * Density
    # - 8 * NDVI
    # - 5 * Albedo
    # + Noise
    gdf['lst'] = 25 + (10 * gdf['building_density']) - (8 * gdf['ndvi']) - (5 * gdf['albedo']) + np.random.normal(0, 1.5, n_samples)
    
    # Cooling Energy Demand (kWh)
    # Strongly LST dependent, also Building Height (Volume) and Density
    # Energy ~ Volume * (LST - IndoorTemp) * Efficiency
    # Indoor Temp target = 24C
    # Assuming Cooling Degree Days logic instantaneous
    delta_t = np.maximum(0, gdf['lst'] - 24)
    floor_area_estimate = gdf['building_density'] * (resolution**2) * (gdf['building_height'] / 3) # approx floors
    
    # kWh = coefficient * Volume * DeltaT
    # This is a very rough physical approximation to create the signal
    gdf['cooling_energy'] = 0.005 * floor_area_estimate * delta_t + np.random.normal(0, 50, n_samples)
    gdf['cooling_energy'] = np.clip(gdf['cooling_energy'], 0, None) # No negative energy
    
    # 4. Add mock satellite bands (Landsat 8)
    # Band 10 (TIRS) ~ LST
    # Band 4 (Red), Band 5 (NIR) -> derived NDVI
    # We reverse engineer bands from the derived features to be consistent
    gdf['band_4'] = 0.1 # Red, simplified
    # NDVI = (NIR - Red) / (NIR + Red) => NIR = Red * (1+NDVI)/(1-NDVI)
    gdf['band_5'] = gdf['band_4'] * (1 + gdf['ndvi']) / (1 - gdf['ndvi'])
    
    # Cleanup intermediate
    gdf = gdf.drop(columns=['centroid', 'dist_to_center'])
    
    return gdf

if __name__ == "__main__":
    # Test generation
    try:
        df = generate_synthetic_grid(bounds=(0, 0, 2000, 2000))
        print(f"Generated {len(df)} grid cells.")
        print(df.head())
        print(df.describe())
    except ImportError as e:
        print(f"ImportError: {e}. Make sure dependencies are installed.")
