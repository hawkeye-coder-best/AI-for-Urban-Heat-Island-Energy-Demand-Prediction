import optuna
from src.models.trainers import get_trainer
from src.models.validation import SpatialKFold
import numpy as np
from sklearn.metrics import mean_squared_error

class OptunaTuner:
    def __init__(self, model_type: str, n_trials: int = 20, random_state: int = 42):
        self.model_type = model_type
        self.n_trials = n_trials
        self.random_state = random_state
        
    def objective(self, trial, X, y):
        # Define hyperparameter search space
        params = {}
        if self.model_type == 'xgboost':
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
                'max_depth': trial.suggest_int('max_depth', 3, 10),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
                'subsample': trial.suggest_float('subsample', 0.5, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
                'random_state': self.random_state
            }
        elif self.model_type == 'lightgbm':
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
                'num_leaves': trial.suggest_int('num_leaves', 20, 100),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
                'feature_fraction': trial.suggest_float('feature_fraction', 0.5, 1.0),
                'random_state': self.random_state
            }
        elif self.model_type == 'rf':
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 50, 300),
                'max_depth': trial.suggest_int('max_depth', 5, 20),
                'min_samples_split': trial.suggest_int('min_samples_split', 2, 10),
                'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 4),
                'random_state': self.random_state
            }
            
        # Spatial CV
        skf = SpatialKFold(n_splits=3, random_state=self.random_state)
        rmse_scores = []
        
        for train_idx, val_idx in skf.split(X):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
            
            # Drop geometry if present before training, as models can't handle it
            # Assuming specific feature columns selection happens outside or handled here
            # For robustness, drop 'geometry' col
            X_train_num = X_train.select_dtypes(include=[np.number])
            X_val_num = X_val.select_dtypes(include=[np.number])
            
            trainer = get_trainer(self.model_type, params)
            trainer.fit(X_train_num, y_train)
            preds = trainer.predict(X_val_num)
            rmse = np.sqrt(mean_squared_error(y_val, preds))
            rmse_scores.append(rmse)
            
        return np.mean(rmse_scores)
        
    def optimize(self, X, y):
        study = optuna.create_study(direction='minimize')
        study.optimize(lambda trial: self.objective(trial, X, y), n_trials=self.n_trials)
        return study.best_params
