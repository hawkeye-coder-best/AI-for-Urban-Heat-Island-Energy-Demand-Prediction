import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from src.models.validation import SpatialKFold
from src.models.trainers import get_trainer

class StackingEnsemble:
    """
    Stacking Ensemble that uses Spatial K-Fold to generate meta-features.
    """
    def __init__(self, base_models: dict, meta_model=None, n_splits=5, random_state=42):
        """
        Args:
            base_models: Dict of {name: (model_type, params)}
            meta_model: Sklearn-compatible regressor. Defaults to RidgeCV.
        """
        self.base_models_config = base_models
        self.trained_base_models = {} # List of models trained on full data
        self.meta_model = meta_model if meta_model else RidgeCV()
        self.n_splits = n_splits
        self.random_state = random_state
        
    def fit(self, X, y):
        # 1. Generate OOF predictions for meta-model training
        skf = SpatialKFold(n_splits=self.n_splits, random_state=self.random_state)
        meta_features = pd.DataFrame(index=X.index, columns=self.base_models_config.keys())
        
        print("Generating meta-features...")
        X_num = X.select_dtypes(include=[np.number])
        
        # We need to iterate folds once and train all models to ensure same folds used
        for train_idx, val_idx in skf.split(X):
            X_train_fold, X_val_fold = X_num.iloc[train_idx], X_num.iloc[val_idx]
            y_train_fold = y.iloc[train_idx]
            
            for name, (m_type, params) in self.base_models_config.items():
                trainer = get_trainer(m_type, params)
                trainer.fit(X_train_fold, y_train_fold)
                preds = trainer.predict(X_val_fold)
                meta_features.loc[X.index[val_idx], name] = preds
                
        # 2. Train meta-model on meta-features
        print("Training meta-model...")
        self.meta_model.fit(meta_features, y)
        
        # 3. Retrain base models on full data for inference
        print("Retraining base models on full data...")
        for name, (m_type, params) in self.base_models_config.items():
            trainer = get_trainer(m_type, params)
            trainer.fit(X_num, y)
            self.trained_base_models[name] = trainer
            
        return self
        
    def predict(self, X):
        X_num = X.select_dtypes(include=[np.number])
        meta_features = pd.DataFrame(index=X.index, columns=self.base_models_config.keys())
        
        for name, trainer in self.trained_base_models.items():
            meta_features[name] = trainer.predict(X_num)
            
        return self.meta_model.predict(meta_features)
