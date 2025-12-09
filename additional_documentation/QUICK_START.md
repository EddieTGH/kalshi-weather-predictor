# Quick Start Guide

## Your Hypothesis - Implemented Features

Your hypothesis stated that temperature depends on:

1. **Day of year** ✅ Implemented as temporal features
2. **Historical temperatures on same day** ✅ Implemented as historical features
3. **Last 7 days of weather** ✅ Implemented as lagged, rolling, and trend features

## Additional Features Added

Based on weather science, I also added:

- Rolling statistics (7/14/30-day windows)
- Cyclical encodings for seasonality
- Temperature change trends
- Multiple lagged features (1-3 days)

## Quick Commands

### 1. Collect Data (Run Once)

```bash
python collect_data.py --years 30
```

### 2. Train Model

```bash
python train.py --data data/raw_weather_data.csv --model xgboost
```

### 3. Make Predictions

Predict a specific date:

```bash
python predict.py --model results/20251123_191715/XGBoost.pkl --date 2025-11-24
```

Predict next 7 days:

```bash
python predict.py --model outputs/XGBoost_[timestamp].pkl --n-days 7
```

### 4. Update Data (Periodically)

```bash
python collect_data.py --update
```

## Architecture Overview

### Modular Components

1. **[api.py](api.py)** - Weather data API client

   - `WeatherDataAPI` class fetches data from NOAA
   - Handles pagination and date chunking
   - Easy to add new data types

2. **[collect_data.py](collect_data.py)** - Data collection

   - `DataCollector` class transforms API data to CSV
   - Supports incremental updates
   - Pivots data to daily format

3. **[feature_engineering.py](feature_engineering.py)** - Feature pipeline

   - `FeatureEngineer` class creates all features
   - Modular design - each feature type has its own method
   - Easy to add/remove features

4. **[models/base_model.py](models/base_model.py)** - Model interface

   - `BaseModel` abstract class defines interface
   - All models implement: train(), predict(), evaluate()
   - Makes model switching trivial

5. **[models/xgboost_model.py](models/xgboost_model.py)** - XGBoost implementation

   - Inherits from `BaseModel`
   - Includes feature importance
   - Configurable hyperparameters

6. **[train.py](train.py)** - Training pipeline

   - `WeatherPredictionPipeline` orchestrates everything
   - Chronological data splitting (critical for time series)
   - Saves models, metrics, and feature importance

7. **[predict.py](predict.py)** - Prediction script
   - `WeatherPredictor` loads trained models
   - Makes predictions on new dates
   - Handles feature engineering for inference

## Switching Models

To use a different model (e.g., Random Forest):

1. Create `models/random_forest_model.py`:

```python
from models.base_model import BaseModel
from sklearn.ensemble import RandomForestRegressor

class RandomForestModel(BaseModel):
    def __init__(self, **kwargs):
        super().__init__("RandomForest")
        self.params = kwargs

    def train(self, X_train, y_train, **kwargs):
        self.model = RandomForestRegressor(**self.params)
        self.model.fit(X_train, y_train)
        self.feature_names = X_train.columns.tolist()
        self.is_trained = True

    def predict(self, X):
        return self.model.predict(X[self.feature_names])
```

2. Update `train.py` to import and use it:

```python
from models.random_forest_model import RandomForestModel

# In train_model():
elif model_type.lower() == "randomforest":
    self.model = RandomForestModel(n_estimators=100)
```

3. Train:

```bash
python train.py --model randomforest
```

## Adding New Features

Edit `feature_engineering.py`:

```python
def create_my_new_features(self, df):
    """Create custom features."""
    df = df.copy()
    # Add your feature logic here
    df['my_feature'] = ...
    return df

def create_features(self, df):
    # Add to the pipeline
    df = self.create_temporal_features(df)
    df = self.create_historical_features(df)
    df = self.create_my_new_features(df)  # Your new features
    # ... rest of features
    return df
```

Re-run training - features are automatically updated!

## Expected Performance

With 30 years of data, expect:

- **MAE**: 3-5°F (mean absolute error)
- **RMSE**: 4-6°F (penalizes large errors)
- **R²**: 0.85-0.92 (explains 85-92% of variance)

Performance improves with:

- More years of data
- Adding recommended data types (pressure, humidity, etc.)
- Hyperparameter tuning
- Ensemble methods

## Troubleshooting

**API rate limits**: The data collection script chunks requests by year to avoid limits.

**Missing data**: Some weather metrics may not be available for all dates. Features handle this gracefully with forward/backward fill.

**Memory issues**: If training on very large datasets, reduce `windows` in rolling features or use fewer lag days.

## Next Steps

1. **Hyperparameter tuning**: Use GridSearchCV or Optuna
2. **Try different models**: RandomForest, LightGBM, Neural Networks
3. **Add more data**: Include pressure, humidity, cloud cover
4. **Ensemble models**: Combine XGBoost + Random Forest predictions
5. **Deploy**: Wrap in Flask/FastAPI for production use
