# Enhanced Model Features - Quick Reference

## Feature Summary (29 total features)

```
INPUT FEATURES (28)                          TARGET (1)
├─────────────────────────┐                  │
│                         │                  │
│  TEMPERATURE (6)        │                  │  TMAX
│  ├─ temp_max_so_far     │                  │  └─ Daily high temp (°F)
│  ├─ temp_min_morning    │                  │     [What we're predicting]
│  ├─ temp_mean_morning   │─────┐            │
│  ├─ temp_std_morning    │     │            │
│  ├─ num_obs_morning     │     │            │
│  └─ temp_trend          │     │            │
│                         │     │            │
│  WEATHER VARS (7)       │     │            │
│  ├─ dwpf_mean          │     │            │
│  ├─ dwpf_min           │     │            │
│  ├─ dwpf_max           │     ├─── MODEL ───┤
│  ├─ sknt_mean          │     │   (XGBoost) │
│  ├─ sknt_max           │     │            │
│  ├─ relh_mean          │     │            │
│  └─ p01i_sum           │     │            │
│                         │     │            │
│  FORECASTS (4)          │     │            │
│  ├─ forecast_high       │     │            │
│  ├─ forecast_low        │     │            │
│  ├─ forecast_precip     │─────┘            │
│  └─ forecast_wind       │                  │
│                         │                  │
│  LAG FEATURES (3)       │                  │
│  ├─ tmax_lag_1d        │                  │
│  ├─ tmax_lag_2d        │                  │
│  └─ tmax_lag_3d        │                  │
│                         │                  │
│  TEMPORAL (8)           │                  │
│  ├─ day_of_year        │                  │
│  ├─ month              │                  │
│  ├─ day_of_week        │                  │
│  ├─ day_of_year_sin    │                  │
│  ├─ day_of_year_cos    │                  │
│  ├─ month_sin          │                  │
│  └─ month_cos          │                  │
│                         │                  │
└─────────────────────────┘                  │
```

---

## Data Source Mapping

```
┌─────────────────────────────────────────────────────────────┐
│                     DATA SOURCES                             │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  IEM ASOS (KDEN Station)                                    │
│  ├─ API: mesonet.agron.iastate.edu/cgi-bin/request/asos.py │
│  ├─ Frequency: Sub-hourly (5-min + hourly)                 │
│  ├─ Latency: 5-15 minutes                                   │
│  └─ Provides:                                                │
│     ├─ Temperature features (6)                             │
│     └─ Weather variables (7)                                │
│                                                              │
│  OpenMeteo Archive/Forecast                                  │
│  ├─ API (historical): archive-api.open-meteo.com/v1/archive│
│  ├─ API (live): api.open-meteo.com/v1/forecast            │
│  ├─ Frequency: Updated every 1-6 hours                      │
│  └─ Provides:                                                │
│     └─ Forecast features (4)                                │
│                                                              │
│  NOAA GHCN Daily / Your Database                            │
│  ├─ API: ncei.noaa.gov/access/services/data/v1            │
│  ├─ Frequency: Daily                                        │
│  ├─ Latency: Next day                                       │
│  └─ Provides:                                                │
│     └─ Lag features (3)                                     │
│                                                              │
│  System Clock / Date Calculation                             │
│  └─ Provides:                                                │
│     └─ Temporal features (8)                                │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

---

## Feature Importance (Top 10)

Based on `outputs/enhanced_20251128_132141/enhanced_importance_20251128_132141.csv`:

```
Rank  Feature                Importance  Category
────────────────────────────────────────────────────
 1.   forecast_high           High       Forecast
 2.   temp_max_so_far         High       Temperature
 3.   tmax_lag_1d            High       Lag
 4.   temp_mean_morning       Medium     Temperature
 5.   day_of_year_sin        Medium     Temporal
 6.   day_of_year_cos        Medium     Temporal
 7.   tmax_lag_2d            Medium     Lag
 8.   forecast_low           Medium     Forecast
 9.   temp_trend             Low        Temperature
10.   dwpf_mean              Low        Weather
```

**Key Insight:** Forecasts and current observations are most important, followed by recent history and seasonality.

---

## Data Availability for Predictions

| Feature Category | Available? | Latency   | API Cost | Difficulty |
| ---------------- | ---------- | --------- | -------- | ---------- |
| **Temperature**  | ✅ YES     | 5-15 min  | FREE     | Easy       |
| **Weather Vars** | ✅ YES     | 5-15 min  | FREE     | Easy       |
| **Forecasts**    | ✅ YES     | 1-6 hours | FREE     | Easy       |
| **Lag Features** | ✅ YES     | 1 day     | FREE     | Easy       |
| **Temporal**     | ✅ YES     | Instant   | FREE     | Trivial    |

**Bottom Line:** All features are freely available with low latency!

---

## Prediction Workflow (Pseudocode)

```python
# Daily at noon MST (12:00 PM local time)

def predict_daily_high(date):
    # 1. Fetch morning observations (6 AM - 12 PM)
    observations = fetch_iem_asos(
        station='KDEN',
        start=f'{date} 00:00:00',
        end=f'{date} 12:00:00'
    )

    # 2. Calculate temperature features
    temp_features = calculate_temp_stats(
        observations,
        cutoff_hour=12
    )
    # → temp_max_so_far, temp_min_morning, temp_mean_morning,
    #   temp_std_morning, temp_trend, num_obs_morning

    # 3. Calculate weather variable features
    weather_features = calculate_weather_stats(
        observations,
        cutoff_hour=12
    )
    # → dwpf_mean, dwpf_min, dwpf_max, sknt_mean, sknt_max,
    #   relh_mean, p01i_sum

    # 4. Fetch today's forecast
    forecast = fetch_openmeteo_forecast(
        lat=39.8561,
        lon=-104.6737,
        date=date
    )
    # → forecast_high, forecast_low, forecast_precip, forecast_wind

    # 5. Get recent daily highs
    lag_features = get_recent_highs(
        station='KDEN',
        reference_date=date,
        lags=[1, 2, 3]
    )
    # → tmax_lag_1d, tmax_lag_2d, tmax_lag_3d

    # 6. Calculate temporal features
    temporal_features = calculate_temporal(date)
    # → day_of_year, month, day_of_week,
    #   day_of_year_sin, day_of_year_cos, month_sin, month_cos

    # 7. Combine all features
    feature_vector = pd.DataFrame({
        **temp_features,
        **weather_features,
        **forecast,
        **lag_features,
        **temporal_features
    })

    # 8. Load model and predict
    model = load_model('outputs/enhanced_model_*.pkl')
    predicted_high = model.predict(feature_vector)[0]

    return predicted_high
```

---

## Key Constraints & Considerations

### ⏰ Timing

- **Must wait until noon** to collect morning observations
- Daily high typically occurs 2-4 PM (so you're predicting 2-4 hours ahead)
- Forecasts should be from the morning or previous evening

### 📊 Data Quality

- **Critical:** Morning temperature observations (without these, model fails)
- **Important:** Forecasts (biggest accuracy driver), lag features (trends)
- **Nice to have:** Weather variables (marginal improvement)

### 🔄 Missing Data

- If observations are missing → Cannot make prediction (need morning data)
- If forecast is missing → Use model without forecast (less accurate)
- If lag features are missing → Use model without lags (loses trend info)

### 🎯 Model Accuracy

- **With all features:** MAE ~1.5-2.0°F
- **Without forecasts:** MAE ~2.5-3.0°F
- **Temperature only:** MAE ~3.0-3.5°F

---

## Example API Calls

### 1. Get Morning Observations (IEM ASOS)

```bash
# Fetch KDEN observations for today
curl "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?\
station=KDEN&\
data=tmpf,dwpf,relh,drct,sknt,alti,p01i&\
year1=2025&month1=12&day1=1&\
year2=2025&month2=12&day2=1&\
tz=America/Denver&\
format=onlycomma&\
report_type=1&report_type=2"
```

### 2. Get Today's Forecast (OpenMeteo)

```bash
# Fetch forecast for Denver
curl "https://api.open-meteo.com/v1/forecast?\
latitude=39.8561&\
longitude=-104.6737&\
daily=temperature_2m_max,temperature_2m_min,precipitation_sum,windspeed_10m_max&\
temperature_unit=fahrenheit&\
timezone=America/Denver"
```

### 3. Get Recent Daily Highs (IEM Daily)

```bash
# Fetch last 3 days of daily summaries
curl "https://mesonet.agron.iastate.edu/cgi-bin/request/daily.py?\
station=DEN&\
year1=2025&month1=11&day1=28&\
year2=2025&month2=11&day2=30&\
format=onlycomma"
```

---

## Files Reference

### Training Scripts

- `collect_enhanced_training_data.py` - Collects and prepares training data
- `train_enhanced_model.py` - Trains XGBoost model

### Data Files

- `data/enhanced_training_data.csv` - Complete training dataset (1,090 rows)
- `data/kden_timeseries_3yr.csv` - Raw intraday observations
- `data/forecast_history.csv` - Historical forecast data
- `data/raw_weather_data.csv` - Historical daily highs/lows

### Model Files

- `outputs/enhanced_model_20251128_132141.pkl` - Trained model
- `outputs/enhanced_importance_20251128_132141.csv` - Feature importance
- `outputs/enhanced_predictions_20251128_132141.csv` - Test predictions

### Utilities

- `models/shared/iem_api.py` - IEM API client
- `models/shared/timeseries_features.py` - Feature engineering functions
- `enhanced_model_with_forecasting/enhanced_forecast_collector.py` - Forecast fetcher

---

## Next Steps for Deployment

1. **Create prediction script** (`predict.py`)

   - Fetch real-time data from APIs
   - Calculate features
   - Load model and predict

2. **Set up data pipeline**

   - Save daily highs to database for lag features
   - Schedule script to run at noon daily
   - Log predictions vs actuals

3. **Monitor performance**

   - Track MAE over time
   - Identify when retraining is needed
   - Alert on data quality issues

4. **Consider improvements**
   - Add more weather models (ensemble forecasting)
   - Include additional stations (spatial averaging)
   - Use recent predictions as features

---

## Questions? See Full Documentation

- **Full breakdown:** `FEATURE_BREAKDOWN.md`
- **Model implementation:** `nws_model_no_forecasting/NWS_MODEL_IMPLEMENTATION.md`
- **Forecast integration:** `README_FORECAST_INTEGRATION.md`
- **Quick start:** `QUICK_START.md`

