import numpy as np
import pandas as pd

def calculate_ndvi(red_band: pd.Series, nir_band: pd.Series) -> pd.Series:
    """
    Calculates Normalized Difference Vegetation Index.
    NDVI = (NIR - Red) / (NIR + Red)
    """
    return (nir_band - red_band) / (nir_band + red_band + 1e-6)

def calculate_ndbi(swir_band: pd.Series, nir_band: pd.Series) -> pd.Series:
    """
    Calculates Normalized Difference Built-up Index.
    NDBI = (SWIR - NIR) / (SWIR + NIR)
    """
    return (swir_band - nir_band) / (swir_band + nir_band + 1e-6)

def estimate_sky_view_factor(
    building_height: pd.Series,
    building_density: pd.Series,
    road_width: float = 20.0
) -> pd.Series:
    """
    Estimates Sky View Factor (SVF) based on urban morphology.
    SVF is critical for UHI: lower SVF = reduced night-time cooling.
    
    Formula is an approximation for an infinite canyon model:
    SVF ~ cos(atan(H / (0.5 * W)))
    Where W is effective street width ~ derived from density.
    """
    # Effective "canyon width" can be approximated inversely to density
    # High density -> narrow gaps.
    # We normalize density 0-1.
    # W_eff = road_width * (1 / density) ... carefully handle div zero
    w_eff = road_width * (1.0 / (building_density + 0.1))
    
    # H = building_height
    # Aspect Ratio = H / (0.5 * W_eff)
    aspect_ratio = building_height / (0.5 * w_eff)
    
    svf = np.cos(np.arctan(aspect_ratio))
    return svf

def calculate_cooling_load(
    lst: pd.Series,
    base_temp: float = 24.0,
    building_volume: pd.Series = None,
    u_value: float = 0.5
) -> pd.Series:
    """
    Physics-guided estimate of cooling load.
    
    Q = U * A * (T_outdoor - T_indoor)
    
    Args:
        lst: Land Surface Temperature (proxy for outdoor ambient, usually T_air approx LST - 2 to 5 depending on time)
        base_temp: Indoor target temperature.
        building_volume: Proxy for surface area (Volume^(2/3)).
        u_value: Thermal transmittance.
    """
    # T_air approximation (Linear relation for simplicity in this demo)
    t_air = 0.8 * lst + 5.0 
    
    delta_t = np.maximum(0, t_air - base_temp)
    
    # If volume not provided, assume unit.
    if building_volume is None:
        return delta_t * 100 # Dummy scale
        
    return u_value * (building_volume ** 0.66) * delta_t # Surface area proportional to V^(2/3)
