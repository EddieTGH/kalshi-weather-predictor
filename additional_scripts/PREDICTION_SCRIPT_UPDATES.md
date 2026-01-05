# Prediction Script Updates

## Summary of Changes to `predict_with_enhanced_model.py`

### 1. Auto-Model Selection Based on Cutoff Hour

**Before:**
- Had to manually specify model path
- Default path was hardcoded and outdated

**After:**
- Automatically finds the latest model for the specified cutoff hour
- Searches in `../enhanced_model_with_forecasting/outputs/` for pattern `*_XXhr`
- Falls back to manual path if needed via `--model` argument

### 2. User-Friendly Cutoff Hour Selection

**Before:**
- `--cutoff-hour` parameter existed but didn't select model

**After:**
- `--cutoff-hour {7,9,12}` now determines which model to use
- Only allows valid choices: 7, 9, or 12
- Automatically finds corresponding model file
- Warns if current time is before cutoff hour

### 3. Data Source Verification

**Added verification that the script uses:**
- ✓ **NWS API** for recent observations (<24 hours old)
- ✓ **1-minute API** for historical observations (>24 hours old)
- ✓ **OpenMeteo Current API** for most up-to-date forecasts (today/future)
- ✓ **OpenMeteo Historical API** for past date forecasts

### 4. GFS-Only Mode

**Before:**
- Fetched all 3 models (GFS, ICON, GEM)
- Expected ensemble features

**After:**
- Only fetches GFS forecasts (matches training data)
- Updated expected features to match `GFS_ONLY=True` training
- Removed ICON, GEM, and ensemble feature expectations

### 5. Advanced Intraday Features

**Updated expected features to include all 26 advanced intraday features:**
- Timing & peak analysis (3 features)
- Recent momentum (4 features)
- Warming rates & acceleration (4 features)
- Temperature trajectory (3 features)
- Morning phase analysis (4 features)
- Volatility (3 features)
- Hourly snapshots (6 features)

**Total features:** 49 (excluding TMAX target)

## Usage Examples

### Basic Usage (Auto-selects model)

```bash
# Use 7am model (call at 7am)
python predict_with_enhanced_model.py --cutoff-hour 7

# Use 9am model (call at 9am)
python predict_with_enhanced_model.py --cutoff-hour 9

# Use 12pm model (call at noon) - DEFAULT
python predict_with_enhanced_model.py --cutoff-hour 12
```

### Advanced Usage

```bash
# Predict for specific date
python predict_with_enhanced_model.py --date 2025-12-30 --cutoff-hour 12

# With actual temperature for error calculation
python predict_with_enhanced_model.py --date 2025-12-30 --cutoff-hour 12 --actual 52.0

# Manual model selection
python predict_with_enhanced_model.py --cutoff-hour 12 --model /path/to/model.pkl
```

## How It Works

### Model Auto-Detection Logic

1. User specifies `--cutoff-hour X`
2. Script searches `enhanced_model_with_forecasting/outputs/` for directories matching `*_XXhr`
3. Selects the most recent directory (sorted by timestamp)
4. Finds `.pkl` file in that directory
5. Loads model and makes prediction

### Data Freshness Guarantees

**For today's predictions:**
- Uses NWS API → Most recent observations (updated continuously)
- Uses OpenMeteo Current API → Latest forecast run (updated 4x daily)

**For historical predictions:**
- Uses 1-minute API → Complete historical observations
- Uses OpenMeteo Historical API → Actual historical forecasts

### Warning System

The script warns you if:
- Current time is before the specified cutoff hour (incomplete data)
- Using observations from a different date than target date
- Missing features that need to be filled with defaults

## Feature Matching

The script now matches the exact training data configuration:

**Training Data:** `enhanced_model_with_forecasting/data/enhanced_training_data.csv`
- 49 features + TMAX target
- GFS forecasts only
- All 26 advanced intraday features
- No ICON/GEM/ensemble features

**Prediction Script:** `predict_with_enhanced_model.py`
- Expects same 49 features
- Fetches GFS forecasts only
- Generates all 26 advanced intraday features
- No ICON/GEM/ensemble features

## Verification Checklist

When you run the script, verify these appear in the output:

- ✓ "Auto-selected model for XXhr cutoff"
- ✓ "DATA SOURCES VERIFICATION"
- ✓ "Observations: NWS API (most up-to-date, <24hr)"
- ✓ "Forecasts: OpenMeteo Current API (most up-to-date, live forecasts)"
- ✓ "Fetching CURRENT GFS forecast (target date is today or future)"
- ✓ "Using GFS model only (matches training configuration)"

## Common Scenarios

### Scenario 1: Making a prediction at 7am
```bash
python predict_with_enhanced_model.py --cutoff-hour 7
```
→ Uses 7hr model, NWS observations up to 7am, current GFS forecast

### Scenario 2: Making a prediction at noon
```bash
python predict_with_enhanced_model.py --cutoff-hour 12
```
→ Uses 12hr model, NWS observations up to 12pm, current GFS forecast

### Scenario 3: Validating yesterday's prediction
```bash
python predict_with_enhanced_model.py --date 2025-12-29 --cutoff-hour 12 --actual 48.5
```
→ Uses 12hr model, historical observations, historical GFS forecast, calculates error

### Scenario 4: No model found
```bash
python predict_with_enhanced_model.py --cutoff-hour 9
# If no 9hr model exists:
✗ No model found for cutoff hour 09hr
  Available models:
    - 20251230_234911_07hr
    - 20251230_232147_12hr
```
→ Shows you what models are available

## Next Steps

To create models for different cutoff hours:

```bash
# Create 7hr model
cd enhanced_model_with_forecasting
python collect_enhanced_training_data.py --cutoff_hour 7
python train_enhanced_model.py --cutoff_hour 7

# Create 9hr model
python collect_enhanced_training_data.py --cutoff_hour 9
python train_enhanced_model.py --cutoff_hour 9
```

Each will create output in `outputs/YYYYMMDD_HHMMSS_XXhr/` directory.
