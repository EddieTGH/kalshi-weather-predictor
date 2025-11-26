# Weather Observation & Forecast Integration

## Overview

This system polls NOAA weather observations and compares them against forecast data in real-time.

## Architecture

### Modular Design

The system is split into two main modules for maintainability:

1. **`forecast_fetcher.py`** - Forecast data management
2. **`poll_weather_api.py`** - Observation polling and logging

---

## Module: `forecast_fetcher.py`

### Class: `ForecastManager`

Handles all forecast-related operations.

#### Key Methods:

- **`fetch_forecast()`**
  - Fetches hourly forecast from NOAA weather.gov API
  - Returns dict mapping datetime → temperature (°F)
  - Updates internal cache

- **`get_forecast(observation_time_mst)`**
  - Gets forecast temperature for a specific observation time
  - **Logic:**
    - 0-30 mins: Use previous hour's forecast
    - 35-60 mins: Use next hour's forecast
  - Returns: float (°F) or None

- **`needs_refresh()`**
  - Checks if forecast data should be refreshed
  - Default: Every 2 hours

- **`print_forecast_summary()`**
  - Prints next 24 hours of forecast data

#### Configuration:

```python
forecast_manager = ForecastManager(
    station_lat=39.8561,  # KDEN latitude
    station_lon=-104.6737  # KDEN longitude
)
```

---

## Module: `poll_weather_api.py`

### Main Functions:

- **`try_observation(observation_time_utc)`**
  - Attempts to fetch a single observation
  - Returns: (found_time_utc, temp_f, obs_time_utc) or None

- **`check_observation(observation_time_utc)`**
  - Polls for observation until available
  - 15-min timeout → checks 5-min intervals for next hour
  - Returns: (found_time, temp, obs_time)

- **`main()`**
  - Main polling loop
  - Initializes ForecastManager
  - Fetches observations every 5 minutes + :53 each hour
  - Logs with forecast comparison

---

## Log Format

```
✓ FOUND 08:20:00 Observation AT 08:33:41 | Delay: 14 min | Temp: 23.0°F | Forecasted: 27.0°F | Diff: -4.0°F
```

### Fields:

- **Observation time** (MST): When the observation was taken
- **Found AT** (MST): When we successfully retrieved it
- **Delay**: Minutes between observation and retrieval
- **Temp**: Actual observed temperature
- **Forecasted**: NOAA forecast for that time
- **Diff**: Observed - Forecasted (shows forecast accuracy)

---

## Forecast Selection Logic

The system intelligently chooses which forecast hour to compare against:

### Example:

**Observation at 08:20** (20 minutes past)
- Uses **08:00** forecast (previous hour)

**Observation at 08:40** (40 minutes past)
- Uses **09:00** forecast (next hour)

**Observation at 08:53** (53 minutes past)
- Uses **09:00** forecast (next hour)

### Rationale:

- Early in the hour → conditions closer to previous hour
- Late in the hour → conditions transitioning to next hour

---

## Forecast Refresh

- Forecast data is automatically refreshed every **2 hours**
- Prevents stale forecast comparisons
- Configurable via `refresh_interval_hours`

---

## Usage

```bash
python poll_weather_api.py
```

### On Startup:

1. Fetches current NOAA forecast
2. Displays 24-hour forecast summary
3. Begins polling observations

### During Runtime:

- Polls every 5 seconds for each observation
- Auto-fetches :53 observations each hour
- Compares each observation to forecast
- Logs with delta calculation
- Auto-refreshes forecast every 2 hours

---

## Key Features

✅ **Modular** - Forecast logic separated from polling logic
✅ **Auto-refresh** - Forecast updates every 2 hours
✅ **Smart comparison** - Time-aware forecast selection
✅ **Comprehensive logging** - Full observation + forecast + delta
✅ **Resilient** - Handles missing data gracefully

---

## Extending the System

### Adding New Forecast Sources:

1. Extend `ForecastManager` class
2. Override `fetch_forecast()` method
3. Return same dict format

### Changing Forecast Logic:

Modify `get_forecast()` in `forecast_fetcher.py`:

```python
def get_forecast(self, observation_time_mst):
    # Custom logic here
    if custom_condition:
        forecast_hour = ...
    return self.forecast_data.get(forecast_hour)
```

### Adjusting Refresh Rate:

```python
forecast_manager = ForecastManager()
forecast_manager.refresh_interval_hours = 1  # Refresh every hour
```

---

## Dependencies

- `requests` - HTTP requests to NOAA API
- `datetime` - Time handling and calculations

---

## Error Handling

- **Forecast fetch fails**: Logs warning, continues with N/A for forecast
- **Observation missing**: Skips after timeout, moves to next interval
- **Network errors**: Retries on next poll cycle
