from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer

def create_preprocessor_pipeline(
    numeric_features: list
) -> ColumnTransformer:
    """
    Creates a standard preprocessing pipeline:
    1. Impute missing values (median).
    2. Scale features (StandardScaler).
    """
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features)
        ],
        remainder='passthrough' # Keep geometry and non-numeric
    )
    
    return preprocessor

if __name__ == "__main__":
    print("Pipeline module loaded.")
