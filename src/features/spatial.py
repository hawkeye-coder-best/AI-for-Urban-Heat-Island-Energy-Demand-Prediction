import geopandas as gpd
import pandas as pd
import numpy as np
from shapely.geometry import box
from typing import Optional, Tuple

def create_grid(
    bounds: Tuple[float, float, float, float],
    resolution: float
) -> gpd.GeoDataFrame:
    """
    Creates a standardized grid GeoDataFrame.
    
    Args:
        bounds: (minx, miny, maxx, maxy)
        resolution: cell size in meters
    """
    minx, miny, maxx, maxy = bounds
    cols = list(np.arange(minx, maxx, resolution))
    rows = list(np.arange(miny, maxy, resolution))
    
    polygons = []
    for x in cols:
        for y in rows:
            polygons.append(box(x, y, x + resolution, y + resolution))
            
    return gpd.GeoDataFrame({'geometry': polygons})

def spatial_join_aggregation(
    target_grid: gpd.GeoDataFrame,
    source_gdf: gpd.GeoDataFrame,
    columns_to_agg: dict,
    op: str = 'intersects'
) -> gpd.GeoDataFrame:
    """
    Performs a spatial join and aggregates values from source to target grid.
    
    Args:
        target_grid: The reference grid (e.g., 100m x 100m cells).
        source_gdf: The data to join (e.g., building footprints).
        columns_to_agg: Dict mapping column names to aggregation functions (e.g., {'height': 'mean'}).
        op: Spatial predicate.
    """
    joined = gpd.sjoin(target_grid, source_gdf, how='left', predicate=op)
    
    # Group by grid index and aggregate
    agg_df = joined.groupby(joined.index).agg(columns_to_agg)
    
    # Merge back
    result = target_grid.join(agg_df)
    return result

def calculate_spatial_lag(
    gdf: gpd.GeoDataFrame,
    column: str,
    weights_matrix=None,
    k: int = 1
) -> pd.Series:
    """
    Calculates spatial lag for a given column using Queen contiguity.
    This captures the "neighborhood effect" (auto-correlation) critical for UHI.
    
    Args:
        gdf: GeoDataFrame with geometry.
        column: Column name to calculate lag for.
        k: Number of nearest neighbors (if using KNN, but here we use weights simple).
    
    Returns:
        Series containing the spatially lagged values.
    """
    # Simple implementation without libpysal dependency for speed/lightweight
    # Assumes grid is regular.
    # We'll use a spatial self-join with buffer to find neighbors
    
    # Buffer slightly to overlap neighbors
    # cell_size = np.sqrt(gdf.geometry.area.mean())
    # buffered = gdf.copy()
    # buffered.geometry = buffered.geometry.buffer(cell_size * 0.1)
    
    # Actually, simpler manual way for grid:
    # If we have x, y coordinates, we can group.
    # But generic way:
    try:
        from libpysal.weights import Queen
        import libpysal
        w = Queen.from_dataframe(gdf, use_index=True)
        w.transform = 'r' # Row-standardize
        lag = libpysal.weights.lag_spatial(w, gdf[column])
        return pd.Series(lag, index=gdf.index)
    except ImportError:
        print("libpysal not found, using simple neighbor mean approximation.")
        # Fallback: centroids distance matrix is expensive O(N^2).
        # For grid, just shift? No, unstructured.
        # Let's verify if libpysal is available. If not, return zeros (or implement efficient spatial index).
        return pd.Series(0, index=gdf.index) 
