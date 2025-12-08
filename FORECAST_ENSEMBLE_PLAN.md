# Forecast Ensemble Model Plan

> **⚠️ NOTE**: This plan has been superseded by **NWS_MODEL_IMPLEMENTATION.md**
>
> After clarifying requirements, we're using NWS time series data directly from KDEN sensors (what resolves Kalshi contracts) rather than forecast aggregation.
>
> **See**: `NWS_MODEL_IMPLEMENTATION.md` for the final implementation.

---

## Original Plan (For Reference)

### Overview

Based on the Reddit post's advice to "focus on high accuracy near-term forecasting," this model will aggregate multiple professional weather forecasts and use recent observations to make calibrated predictions for Denver (KDEN).

## Why This Approach?

The Reddit post highlights that real-time NWS data has significant complexity:
- Rounding/conversion errors between Fahrenheit and Celsius
- Differences between hourly and 5-minute station data
- The actual daily high comes from continuous monitoring, not just reported values

**Instead of fighting these complexities**, we focus on what works:
> "I focus on high accuracy near-term forecasting and largely ignore/do not make decisions off the NWS time series information."

## Model Architecture: Forecast Ensemble + Bias Correction

### Data Sources

1. **NOAA Weather.gov API** ✅ (Already implemented)
   - Hourly forecasts for next 7 days
   - Free, reliable, official source

2. **OpenMeteo API** 🆕 (To be added)
   - Multiple weather models (GFS, ECMWF, ICON)
   - Free for non-commercial use
   - Provides ensemble forecasts
   - Hourly + daily max temperature forecasts

3. **Weather Underground** 🆕 (Optional)
   - Community-driven observations
   - Good for recent observation trends

4. **Historical Forecast Performance** 🆕
   - Track each forecast source's accuracy
   - Learn systematic biases

### Features for the Model

#### 1. Forecast Features (Target Day)
- NOAA forecasted high temperature
- OpenMeteo GFS model high
- OpenMeteo ECMWF model high
- OpenMeteo ensemble mean/min/max
- Forecast agreement (std dev across sources)
- Hours until target day

#### 2. Recent Observation Features (Last 1-3 days)
- Actual observed highs (KDEN)
- Forecast error for recent days (predicted - actual)
- Recent temperature trend (warming/cooling)
- Deviation from historical average

#### 3. Forecast Bias Features
- Source-specific bias for this time of year
- Source-specific bias for this temperature range
- Source-specific bias for this lead time (1-day, 2-day, etc.)

#### 4. Temporal Features
- Day of year (seasonality)
- Month
- Day of week
- Days since last major temperature change

#### 5. Meteorological Context
- Forecast temperature change from today
- Forecast precipitation probability
- Forecast wind speed
- Recent precipitation (from observations)

## Model Options

### Option 1: Gradient Boosting (XGBoost/LightGBM)
**Pros:**
- Handles non-linear relationships well
- Can learn complex forecast bias patterns
- Feature importance for interpretability
- Your partner already uses XGBoost successfully

**Cons:**
- Needs sufficient training data
- May overfit if not careful

### Option 2: Linear Ensemble with Learned Weights
**Pros:**
- Simple, interpretable
- Weights show which forecasts are most reliable
- Less prone to overfitting
- Fast to train

**Cons:**
- Assumes linear relationships
- May miss complex patterns

### Option 3: Hybrid Approach (RECOMMENDED)
**Combine both:**
1. Use linear weights to ensemble the raw forecasts
2. Use XGBoost to predict the residual (correction term)
3. Final prediction = weighted_forecast + learned_correction

This leverages the forecasts' base accuracy while learning systematic biases.

## Data Collection Strategy

### Historical Training Data Collection

We need to collect:
1. **Historical forecasts** (retroactive):
   - OpenMeteo provides archive access for past forecasts
   - Collect 1-7 day ahead forecasts for the last 2-3 years

2. **Historical observations**:
   - Already have NOAA KDEN data ✅

3. **Create aligned dataset**:
   ```
   date | actual_high | noaa_1day | noaa_2day | openmeteo_1day | openmeteo_2day | recent_trend | ...
   ```

### Real-Time Data Collection

For production use:
1. Fetch forecasts daily (store with lead time)
2. Collect observations as they become available
3. Update model periodically with new data
4. Track forecast performance in real-time

## Implementation Plan

### Phase 1: Data Collection (Today)
- [ ] Set up OpenMeteo API client
- [ ] Collect 2-3 years of historical forecasts
- [ ] Align with observed temperatures from KDEN
- [ ] Create training dataset

### Phase 2: Feature Engineering (Today)
- [ ] Calculate forecast biases by season/temperature/lead_time
- [ ] Create recent observation trend features
- [ ] Engineer forecast agreement features
- [ ] Build feature pipeline

### Phase 3: Model Development (Today/Tomorrow)
- [ ] Train linear ensemble model
- [ ] Train XGBoost correction model
- [ ] Train hybrid model
- [ ] Evaluate all three approaches

### Phase 4: Evaluation (Tomorrow)
- [ ] Test on holdout set (last 6 months)
- [ ] Compare against:
  - Your partner's XGBoost model
  - Raw NOAA forecast
  - Raw OpenMeteo forecast
  - Simple forecast average
- [ ] Analyze error patterns

### Phase 5: Production Integration (Future)
- [ ] Create daily forecast collection script
- [ ] Set up prediction pipeline
- [ ] Build monitoring dashboard
- [ ] Track real-time performance

## Expected Performance

**Target:** Beat raw forecasts by 0.5-1.5°F MAE

**Reasoning:**
- Professional forecasts are already quite accurate (typically 2-3°F MAE for next-day)
- Ensembling multiple sources typically improves by 10-20%
- Learning systematic biases can add another 10-15% improvement
- Recent observation trends help with micro-climate adjustments

**Conservative estimates:**
- If raw forecasts are ~2.5°F MAE
- Ensemble + bias correction could achieve ~1.8-2.2°F MAE

This would be **better than your partner's model** (4.76°F MAE) because:
- Forecasts have more recent information
- Professional models incorporate complex atmospheric physics
- We're predicting 1 day ahead, not learning general patterns from 30 years

## Key Advantages Over Historical-Only Approach

1. **Recency**: Forecasts use today's atmospheric conditions
2. **Physics**: Professional models solve complex equations
3. **Ensemble wisdom**: Multiple models capture uncertainty
4. **Calibration**: We learn and correct for biases
5. **Adaptability**: Model improves as forecast skills improve

## Next Steps - Let's Start!

**Immediate actions:**
1. Install OpenMeteo API (no auth required)
2. Write script to collect historical forecast data
3. Create aligned training dataset
4. Train initial models

**Would you like me to start with Phase 1: Data Collection?**

I'll create:
- `forecast_collectors/openmeteo_api.py` - OpenMeteo client
- `create_forecast_dataset.py` - Historical data collector
- `data/forecast_training_data.csv` - Training dataset

Then we can move to model training!
