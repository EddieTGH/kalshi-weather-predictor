# Weather Temperature Prediction

A modular, object-oriented ML pipeline for predicting daily high temperatures based on historical weather data.

## Project Structure

```
kalshi_weather/
├── api.py                      # Weather data API client
├── collect_data.py             # Data collection script
├── feature_engineering.py      # Feature engineering pipeline
├── train.py                    # Main training script
├── models/
│   ├── __init__.py
│   ├── base_model.py          # Abstract base model interface
│   └── xgboost_model.py       # XGBoost implementation
├── data/                       # Raw data storage (created automatically)
├── outputs/                    # Trained models and results (created automatically)
└── requirements.txt            # Python dependencies
```

## Features

### Data Features Engineered
Based on your hypothesis, the pipeline creates:

1. **Temporal Features**: day_of_year, month, week, cyclical encodings
2. **Historical Features**: Mean/std/min/max temperatures for same day in previous years
3. **Lagged Features**: Weather from 1-3 days ago
4. **Rolling Features**: 7/14/30-day moving averages and standard deviations
5. **Trend Features**: Temperature changes, min/max over last 7 days

### Current Data Collected
- TMAX: Maximum temperature
- TMIN: Minimum temperature
- TAVG: Average temperature
- SNOW: Snowfall
- PRCP: Precipitation
- AWND: Average wind speed

### Recommended Additional Data
(See comment in `api.py` for details)
- Atmospheric pressure
- Dewpoint temperature
- Cloud cover percentage
- Wind direction
- Relative humidity

## Setup

1. **Install dependencies**:
```bash
pip install -r requirements.txt
```

2. **Set up environment variables**:
Create a `.env` file with your NOAA API credentials:
```
NCDC_TOKEN=your_token_here
BASE_URL=https://www.ncdc.noaa.gov/cdo-web/api/v2/data
```

## Usage

### Step 1: Collect Historical Data

Fetch 30 years of historical weather data:

```bash
python collect_data.py --years 30
```

This will save data to `data/raw_weather_data.csv`.

To update existing data with recent observations:
```bash
python collect_data.py --update
```

### Step 2: Train Model

Train an XGBoost model:

```bash
python train.py --data data/raw_weather_data.csv --model xgboost
```

Full options:
```bash
python train.py \
    --data data/raw_weather_data.csv \
    --model xgboost \
    --target TMAX \
    --train-end-year 2018 \
    --val-end-year 2019 \
    --output-dir outputs
```

The pipeline will:
1. Load raw data
2. Engineer features
3. Split data chronologically (train/validation/test)
4. Train the model
5. Evaluate on validation and test sets
6. Save model, feature importance, and metrics to `outputs/`

## Modular Design

### Easy Model Switching

To use a different model, create a new class inheriting from `BaseModel`:

```python
from models.base_model import BaseModel

class RandomForestModel(BaseModel):
    def train(self, X_train, y_train, **kwargs):
        # Your training code
        pass

    def predict(self, X):
        # Your prediction code
        pass
```

Then import and use in `train.py`:
```python
from models.random_forest_model import RandomForestModel

# In train_model() method:
self.model = RandomForestModel()
```

### Easy Feature Modification

To add/remove features, edit `feature_engineering.py`:

1. Create a new method (e.g., `create_pressure_features()`)
2. Call it in the `create_features()` method

Example:
```python
def create_pressure_features(self, df):
    df = df.copy()
    # Your feature creation logic
    return df

def create_features(self, df):
    df = self.create_temporal_features(df)
    df = self.create_historical_features(df)
    df = self.create_pressure_features(df)  # Add your new features
    # ... other features
    return df
```

### Easy Data Updates

To add new data types from the API, modify `api.py`:

```python
# In fetch_data_range() method:
datatypes = ["TMAX", "TMIN", "TAVG", "SNOW", "PRCP", "AWND", "SLP"]  # Add SLP (pressure)
```

Then re-run data collection:
```bash
python collect_data.py --years 30
```

## Model Evaluation

The pipeline evaluates models using:
- **MAE**: Mean Absolute Error (average prediction error in degrees)
- **RMSE**: Root Mean Squared Error (penalizes large errors more)
- **R²**: Coefficient of determination (how well model explains variance)
- **MAPE**: Mean Absolute Percentage Error

Results are saved to `outputs/metrics_[timestamp].csv`.

## Feature Importance

After training, top features are saved to `outputs/feature_importance_[timestamp].csv`.

To visualize (requires matplotlib):
```python
from models.xgboost_model import XGBoostModel

model = XGBoostModel()
model.load_model('outputs/XGBoost_[timestamp].pkl')
model.plot_feature_importance(top_n=20)
```

## Time-Based Splitting

**Important**: The pipeline uses chronological splitting, NOT random splitting:
- Train: Data up to 2018
- Validation: 2019
- Test: 2020+

This is critical because weather has temporal dependencies. Random splitting would leak future information into training data.

## License

MIT
