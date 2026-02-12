import pandas as pd
import geopandas as gpd
from src.features.computations import estimate_sky_view_factor, calculate_cooling_load

class ScenarioSimulator:
    """
    Handles 'What-If' scenarios by modifying features and re-running predictions.
    """
    def __init__(self, base_gdf: gpd.GeoDataFrame, model):
        """
        Args:
            base_gdf: The baseline geospatial dataframe.
            model: Trained model (StackingEnsemble or compatible regressor).
        """
        self.base_gdf = base_gdf.copy()
        self.model = model
        
    def apply_scenario(self, changes: dict) -> gpd.GeoDataFrame:
        """
        Applies changes to the features and returns a new GeoDataFrame with updated predictions.
        
        Args:
            changes: Dict of modifications, e.g.,
                     {'ndvi_increase': 0.1, 'cool_roof_adoption': 0.5}
        """
        scenario_gdf = self.base_gdf.copy()
        
        # 1. Apply direct interventions
        if 'ndvi_increase' in changes:
            # Increase NDVI by percentage or absolute? Let's say absolute increase cap at 1.0
            increase = changes['ndvi_increase']
            scenario_gdf['ndvi'] = (scenario_gdf['ndvi'] + increase).clip(upper=0.9)
            
            # Updating NDVI affects Albedo (Greener = slightly higher albedo than dark asphalt, but lower than cool roof)
            # Simplistic physical rule: albedo += 0.05 * increase
            scenario_gdf['albedo'] = (scenario_gdf['albedo'] + (0.05 * increase)).clip(upper=0.8)
            
        if 'cool_roof_adoption' in changes:
            # Increase albedo significantly
            # adoption_rate 0-1 implies prob of converting roof.
            # We treat it as mean albedo increase for the cell.
            rate = changes['cool_roof_adoption']
            # Target albedo for cool roofs ~ 0.7. Current average ~ 0.15.
            # New Albedo = Current * (1-rate) + 0.7 * rate
            scenario_gdf['albedo'] = scenario_gdf['albedo'] * (1 - rate) + 0.7 * rate
            
        if 'building_density_reduction' in changes:
             factor = 1 - changes['building_density_reduction']
             scenario_gdf['building_density'] = scenario_gdf['building_density'] * factor
             
             # Recalculate SVF
             scenario_gdf['sky_view_factor'] = estimate_sky_view_factor(
                 scenario_gdf['building_height'], 
                 scenario_gdf['building_density']
             )
             
        # 2. Run Inference for LST
        # We assume the model predicts LST. 
        # If the model predicts Energy directly, we might need a multi-stage approach.
        # Let's assume 'model' returns LST predictions.
        # But wait, our 'StackingEnsemble' predicts the target. Which target?
        # In main.py we'll likely train two models: one for LST, one for Energy.
        # Or Energy depends on LST.
        
        # We will just predict using the stored model assuming it's the LST model
        features = ['building_density', 'building_height', 'road_density', 'ndvi', 'albedo', 'sky_view_factor']
        pred_lst = self.model.predict(scenario_gdf[features])
        scenario_gdf['pred_lst'] = pred_lst
        
        # 3. Calculate Energy Demand (Physics-based or second model)
        # Here we use the physics heuristic from computations.py for the 'What-If' simple feedback loop
        # unless we have a trained ML model for energy too.
        # Let's use the computation heuristic for responsiveness.
        scenario_gdf['pred_cooling_energy'] = calculate_cooling_load(
            lst=scenario_gdf['pred_lst'],
            building_volume=scenario_gdf['building_density'] * scenario_gdf['building_height'] * 10000 # 100x100
        )
        
        return scenario_gdf
