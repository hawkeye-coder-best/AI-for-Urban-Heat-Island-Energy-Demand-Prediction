import shap
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

class ModelExplainer:
    """
    Wrapper for SHAP analysis.
    """
    def __init__(self, model, X_train):
        """
        Args:
            model: The trained model object (e.g., xgboost model).
                   Note: For Stacking, we ideally explain base models or use KernelShap.
                   Here we support explaining a single base model (e.g. the best XGBoost).
            X_train: Background data for SHAP.
        """
        self.model = model
        self.X_train = X_train.select_dtypes(include=[np.number])
        
        # Determine explainer type
        # TreeExplainer is fast for trees
        try:
            self.explainer = shap.TreeExplainer(model)
        except:
            # Fallback to Kernel for generic (slower)
            print("TreeExplainer failed (model might not be tree-based), falling back to KernelExplainer (slow).")
            self.explainer = shap.KernelExplainer(model.predict, shap.kmeans(self.X_train, 10))
            
    def get_shap_values(self, X_sample):
        X_num = X_sample.select_dtypes(include=[np.number])
        shap_values = self.explainer.shap_values(X_num)
        return shap_values
        
    def plot_summary(self, X_sample, plot_type="bar"):
        X_num = X_sample.select_dtypes(include=[np.number])
        shap_values = self.get_shap_values(X_sample)
        shap.summary_plot(shap_values, X_num, plot_type=plot_type)
        
    def plot_dependence(self, col, X_sample):
         X_num = X_sample.select_dtypes(include=[np.number])
         shap_values = self.get_shap_values(X_sample)
         shap.dependence_plot(col, shap_values, X_num)
