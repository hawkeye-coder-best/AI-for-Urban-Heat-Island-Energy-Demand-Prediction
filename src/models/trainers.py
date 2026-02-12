from abc import ABC, abstractmethod
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np
import pandas as pd

class BaseTrainer(ABC):
    def __init__(self, params=None):
        self.params = params if params else {}
        self.model = None
        
    @abstractmethod
    def fit(self, X_train, y_train):
        pass
        
    def predict(self, X_test):
        return self.model.predict(X_test)
        
    def evaluate(self, X_test, y_test):
        preds = self.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        r2 = r2_score(y_test, preds)
        return {"rmse": rmse, "r2": r2}

class XGBoostTrainer(BaseTrainer):
    def fit(self, X_train, y_train):
        self.model = xgb.XGBRegressor(**self.params, n_jobs=-1)
        self.model.fit(X_train, y_train)

class RandomForestTrainer(BaseTrainer):
    def fit(self, X_train, y_train):
        self.model = RandomForestRegressor(**self.params, n_jobs=-1)
        self.model.fit(X_train, y_train)

def get_trainer(model_type: str, params: dict = None):
    if model_type == 'xgboost':
        return XGBoostTrainer(params)
    elif model_type == 'rf':
        return RandomForestTrainer(params)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
