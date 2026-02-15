# Models Directory

This directory stores trained machine learning models.

## Saved Models

After running the notebook, the following models will be saved here:

1. **`random_forest.joblib`** - Current market value prediction model
2. **`future_value_model.joblib`** - Future value projection model
3. **`player_features.csv`** - Feature-engineered player data

## Loading Models

```python
import joblib

# Load the model
model_data = joblib.load('random_forest.joblib')

# Access model and metadata
model = model_data['model']
feature_cols = model_data['feature_cols']
metrics = model_data['metrics']

# Make predictions
predictions = model.predict(X_new)
```

## Model Metrics

The models are evaluated using:
- **MAE** (Mean Absolute Error) - Average prediction error in millions of EUR
- **RMSE** (Root Mean Squared Error) - Penalizes larger errors more
- **R²** (Coefficient of Determination) - Proportion of variance explained
- **MAPE** (Mean Absolute Percentage Error) - Percentage error
