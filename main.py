import sys
import os
import argparse
import pandas as pd
import geopandas as gpd
from src.data.ingestion import SyntheticIngestor
from src.features.computations import estimate_sky_view_factor
from src.models.stacking import StackingEnsemble
# from src.models.optimization import OptunaTuner # Disabled for speed
from sklearn.metrics import mean_squared_error, r2_score
import joblib

def run_pipeline(args):
    print("🚀 Starting Urban Heat Island & Energy Demand Prediction Pipeline (FAST MODE)...")
    
    # 1. Data Ingestion
    print("\n[1/5] Ingesting Data...")
    # Reduced bounds for faster demo execution (1km x 1km)
    ingestor = SyntheticIngestor(bounds=(0, 0, 1000, 1000), resolution=100)
    gdf = ingestor.load_data()
    print(f"      Loaded {len(gdf)} grid cells.")
    
    # 2. Feature Engineering
    print("\n[2/5] Feature Engineering...")
    # (Synthetic generator already does most, but let's ensure SVF is calculated if missing)
    if 'sky_view_factor' not in gdf.columns:
        gdf['sky_view_factor'] = estimate_sky_view_factor(gdf['building_height'], gdf['building_density'])
        
    features = ['building_density', 'building_height', 'road_density', 'ndvi', 'albedo', 'sky_view_factor']
    target = 'lst'
    
    print(f"      Features: {features}")
    print(f"      Target: {target}")
    
    # 3. Model Training (Stacking)
    print("\n[3/5] Training Stacking Ensemble (XGBoost + RF)...")
    
    # Reduced estimators for faster demo
    best_xgb_params = {'n_estimators': 20, 'max_depth': 6, 'learning_rate': 0.1}
    
    # Removed LightGBM to reduce dependency size
    base_models = {
        'xgboost': ('xgboost', best_xgb_params),
        'rf': ('rf', {'n_estimators': 20})
    }
    
    X = gdf[features]
    y = gdf[target]
    
    stacker = StackingEnsemble(base_models, n_splits=3)
    
    # Ensure X is a GeoDataFrame so SpatialKFold can access .geometry
    # (StackingEnsemble will filter out non-numeric columns for training)
    X_gdf = gpd.GeoDataFrame(X, geometry=gdf.geometry)
    
    stacker.fit(X_gdf, y)
    
    # 4. Evaluation
    print("\n[4/5] Evaluation...")
    preds = stacker.predict(X_gdf)
    mse = mean_squared_error(y, preds)
    r2 = r2_score(y, preds)
    
    print(f"\n✅ Pipeline Complete!")
    print(f"   RMSE: {mse**0.5:.4f}")
    print(f"   R²:   {r2:.4f}")
    
    # Save Model
    os.makedirs('models', exist_ok=True)
    joblib.dump(stacker, 'models/uhi_stacking_model.pkl')
    print("   Model saved to models/uhi_stacking_model.pkl")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # parser.add_argument('--tune', action='store_true', help='Run hyperparameter tuning')
    args = parser.parse_args()
    run_pipeline(args)
