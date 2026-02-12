import numpy as np
from sklearn.model_selection import KFold
from sklearn.cluster import KMeans

class SpatialKFold:
    """
    Spatial K-Fold Cross Validation.
    Instead of random shuffling, we cluster data points spatially (e.g., K-Means on coordinates)
    and use clusters as folds. This prevents training on a pixel and testing on its 
    immediate neighbor (spatial autocorrelation leakage).
    """
    def __init__(self, n_splits=5, random_state=42):
        self.n_splits = n_splits
        self.random_state = random_state
        
    def split(self, X, y=None, groups=None):
        """
        X must have 'geometry' or 'centroid' column or be a GeoDataFrame.
        Or X can be just coordinates. 
        For this implementation, we assume X has 'centroid' available or we compute it.
        """
        # We need coordinates for clustering
        if hasattr(X, 'geometry'):
            coords = np.array(list(zip(X.geometry.centroid.x, X.geometry.centroid.y)))
        elif hasattr(X, 'centroid'):
            coords = np.array(list(zip(X.centroid.x, X.centroid.y)))
        else:
             # Fallback if just numeric features passed (assuming first two cols might be x,y? No, unsafe)
             # We assume indices align with a separate geometry source if needed. 
             # For safety, let's assume specific columns 'x', 'y' exist if not geometry
             if 'x' in X.columns and 'y' in X.columns:
                 coords = X[['x', 'y']].values
             else:
                 raise ValueError("SpatialKFold requires geometry or x/y coordinates in X")
                 
        # K-Means clustering to create spatial blocks
        kmeans = KMeans(n_clusters=self.n_splits, random_state=self.random_state, n_init=10)
        labels = kmeans.fit_predict(coords)
        
        # Iterate over folds
        # Fold i: Test set = Cluster i, Train set = All other clusters
        for i in range(self.n_splits):
            test_indices = np.where(labels == i)[0]
            train_indices = np.where(labels != i)[0]
            yield train_indices, test_indices
