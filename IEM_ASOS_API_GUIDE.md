# IEM ASOS API Usage Guide

## Quick Reference: Getting Latest Observations for KDEN

### 🚀 Quick Start - Get Today's Data (Most Common Use Case)

**Direct URL (paste in browser or curl):**

```
https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?station=KDEN&data=tmpf&data=dwpf&data=relh&data=sknt&data=p01i&year1=2025&month1=11&day1=28&year2=2025&month2=11&day2=28&tz=America/Denver&format=onlycomma&latlon=no&missing=M&trace=T&report_type=1&report_type=2
```

**Key Parameters Explained:**

| Parameter           | Value                      | Description                             |
| ------------------- | -------------------------- | --------------------------------------- |
| `station`           | `KDEN`                     | Airport code (Denver International)     |
| `data`              | `tmpf,dwpf,relh,sknt,p01i` | Variables to fetch (comma-separated)    |
| `year1,month1,day1` | `2025,11,28`               | Start date                              |
| `year2,month2,day2` | `2025,11,28`               | End date (same as start for single day) |
| `tz`                | `America/Denver`           | Timezone (MST/MDT)                      |
| `format`            | `onlycomma`                | CSV format (no metadata)                |
| `report_type`       | `1` and `2`                | 1=hourly, 2=5-minute special reports    |
| `missing`           | `M`                        | Character for missing values            |
| `trace`             | `T`                        | Character for trace precipitation       |

---

## Available Data Variables

### Core Variables (Always Available)

```
tmpf    - Temperature (°F)
dwpf    - Dewpoint (°F)
relh    - Relative Humidity (%)
sknt    - Wind Speed (knots)
drct    - Wind Direction (degrees)
p01i    - 1-hour Precipitation (inches)
alti    - Altimeter Setting (inches Hg)
vsby    - Visibility (miles)
```

### Sky Cover Layers

```
skyc1   - Sky Cover Layer 1
skyc2   - Sky Cover Layer 2
skyc3   - Sky Cover Layer 3
skyc4   - Sky Cover Layer 4
skyl1   - Sky Level 1 (feet)
skyl2   - Sky Level 2 (feet)
skyl3   - Sky Level 3 (feet)
skyl4   - Sky Level 4 (feet)
```

### Additional Variables

```
metar   - Raw METAR string
gust    - Wind Gust (knots)
wxcodes - Present Weather codes
ice_accretion_1hr  - Ice Accretion
ice_accretion_3hr
ice_accretion_6hr
peak_wind_gust
peak_wind_drct
peak_wind_time
feel    - Feels Like Temperature (°F)
```

---

## Practical Examples

### Example 1: Get Morning Observations (Today, 6 AM - 12 PM)

**For Prediction Model Input**

```bash
# Replace date with today's date
curl "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?\
station=KDEN&\
data=tmpf&data=dwpf&data=relh&data=sknt&data=p01i&\
year1=2025&month1=11&day1=28&\
year2=2025&month2=11&day2=28&\
tz=America/Denver&\
format=onlycomma&\
report_type=1&report_type=2"
```

**Python Code:**

```python
from datetime import datetime
import requests
import pandas as pd
from io import StringIO

def get_morning_observations():
    """Get today's morning observations (midnight to now)."""

    today = datetime.now()

    # Build URL with parameters
    base_url = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"

    params = {
        'station': 'KDEN',
        'data': 'tmpf,dwpf,relh,sknt,p01i,drct,alti,vsby',
        'year1': today.year,
        'month1': today.month,
        'day1': today.day,
        'year2': today.year,
        'month2': today.month,
        'day2': today.day,
        'tz': 'America/Denver',
        'format': 'onlycomma',
        'latlon': 'no',
        'missing': 'M',
        'trace': 'T',
    }

    # Build URL with report types (multiple values)
    url = base_url + '?' + '&'.join([f'{k}={v}' for k, v in params.items()])
    url += '&report_type=1&report_type=2'  # Hourly + 5-minute

    print(f"Fetching: {url}")

    # Make request
    response = requests.get(url, timeout=30)
    response.raise_for_status()

    # Parse CSV
    df = pd.read_csv(StringIO(response.text))
    df['valid'] = pd.to_datetime(df['valid'])

    # Filter to morning only (before noon)
    morning_df = df[df['valid'].dt.hour < 12]

    print(f"Retrieved {len(morning_df)} observations")
    print(f"Time range: {morning_df['valid'].min()} to {morning_df['valid'].max()}")

    return morning_df

# Usage
morning_obs = get_morning_observations()
print(morning_obs[['valid', 'tmpf', 'dwpf', 'sknt']].head())
```

---

### Example 2: Get Last 3 Hours (Real-Time Monitoring)

```python
from datetime import datetime, timedelta
import requests
import pandas as pd
from io import StringIO

def get_recent_observations(hours=3):
    """Get observations from last N hours."""

    now = datetime.now()
    start = now - timedelta(hours=hours)

    base_url = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"

    params = {
        'station': 'KDEN',
        'data': 'tmpf,dwpf,relh,sknt,p01i',
        'year1': start.year,
        'month1': start.month,
        'day1': start.day,
        'year2': now.year,
        'month2': now.month,
        'day2': now.day,
        'tz': 'America/Denver',
        'format': 'onlycomma',
        'latlon': 'no',
        'missing': 'M',
        'trace': 'T',
    }

    url = base_url + '?' + '&'.join([f'{k}={v}' for k, v in params.items()])
    url += '&report_type=1&report_type=2'

    response = requests.get(url, timeout=30)
    df = pd.read_csv(StringIO(response.text))
    df['valid'] = pd.to_datetime(df['valid'])

    # Filter to exact time window
    df = df[df['valid'] >= start]

    return df

# Usage
recent = get_recent_observations(hours=3)
print(f"Latest observation at: {recent['valid'].max()}")
print(f"Current temp: {recent['tmpf'].iloc[-1]}°F")
```

---

### Example 3: Get Last 7 Days (Historical Analysis)

```python
from datetime import datetime, timedelta
import requests
import pandas as pd
from io import StringIO

def get_last_n_days(days=7):
    """Get observations from last N days."""

    end = datetime.now()
    start = end - timedelta(days=days)

    base_url = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"

    params = {
        'station': 'KDEN',
        'data': 'tmpf,dwpf,relh,sknt,p01i,drct',
        'year1': start.year,
        'month1': start.month,
        'day1': start.day,
        'year2': end.year,
        'month2': end.month,
        'day2': end.day,
        'tz': 'America/Denver',
        'format': 'onlycomma',
        'latlon': 'no',
        'missing': 'M',
        'trace': 'T',
    }

    url = base_url + '?' + '&'.join([f'{k}={v}' for k, v in params.items()])
    url += '&report_type=1&report_type=2'

    response = requests.get(url, timeout=60)
    df = pd.read_csv(StringIO(response.text))
    df['valid'] = pd.to_datetime(df['valid'])

    return df

# Usage
weekly_data = get_last_n_days(days=7)
print(f"Retrieved {len(weekly_data)} observations over 7 days")
```

---

## Using the Built-In API Client

Your codebase has a clean wrapper for the IEM API:

```python
from models.shared.iem_api import IEMDataAPI
from datetime import datetime

# Initialize API client
api = IEMDataAPI(station_id='KDEN')

# Get today's observations
today = datetime.now().strftime('%Y-%m-%d')
observations = api.fetch_observations(
    start_date=today,
    end_date=today,
    include_hourly=True,
    include_5min=True,
    timezone='America/Denver'
)

print(f"Retrieved {len(observations)} observations")
print(observations[['valid', 'tmpf', 'dwpf', 'sknt']].head())

# Filter to morning only
morning = observations[observations['valid'].dt.hour < 12]
print(f"\nMorning observations: {len(morning)}")
```

---

## Complete Production Example: Get Features for Model

This is what you'd use in production to collect data for your prediction model:

```python
from datetime import datetime, timedelta
import requests
import pandas as pd
import numpy as np
from io import StringIO

def get_prediction_features():
    """
    Collect all morning observation features needed for prediction.
    Returns a dict with all temperature and weather features.
    """

    # Get today's date
    today = datetime.now()

    # Build API URL
    base_url = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"

    params = {
        'station': 'KDEN',
        'data': 'tmpf,dwpf,relh,sknt,p01i,drct,alti',
        'year1': today.year,
        'month1': today.month,
        'day1': today.day,
        'year2': today.year,
        'month2': today.month,
        'day2': today.day,
        'tz': 'America/Denver',
        'format': 'onlycomma',
        'latlon': 'no',
        'missing': 'M',
        'trace': 'T',
    }

    url = base_url + '?' + '&'.join([f'{k}={v}' for k, v in params.items()])
    url += '&report_type=1&report_type=2'

    # Fetch data
    print(f"Fetching observations for {today.strftime('%Y-%m-%d')}...")
    response = requests.get(url, timeout=30)
    response.raise_for_status()

    # Parse CSV
    df = pd.read_csv(StringIO(response.text))
    df['valid'] = pd.to_datetime(df['valid'])

    # Clean data - replace 'M' with NaN
    for col in ['tmpf', 'dwpf', 'relh', 'sknt', 'p01i']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Filter to morning observations (before noon)
    morning_df = df[df['valid'].dt.hour < 12].copy()

    if len(morning_df) == 0:
        raise ValueError("No morning observations available yet")

    # Calculate temperature features
    morning_df['hour_decimal'] = morning_df['valid'].dt.hour + morning_df['valid'].dt.minute / 60

    # Basic stats
    temp_max_so_far = morning_df['tmpf'].max()
    temp_min_morning = morning_df['tmpf'].min()
    temp_mean_morning = morning_df['tmpf'].mean()
    temp_std_morning = morning_df['tmpf'].std()
    num_obs_morning = len(morning_df)

    # Temperature trend (linear regression)
    valid_temps = morning_df[['hour_decimal', 'tmpf']].dropna()
    if len(valid_temps) >= 2:
        temp_trend = np.polyfit(valid_temps['hour_decimal'], valid_temps['tmpf'], 1)[0]
    else:
        temp_trend = 0.0

    # Weather variable features
    dwpf_mean = morning_df['dwpf'].mean()
    dwpf_min = morning_df['dwpf'].min()
    dwpf_max = morning_df['dwpf'].max()
    sknt_mean = morning_df['sknt'].mean()
    sknt_max = morning_df['sknt'].max()
    relh_mean = morning_df['relh'].mean()
    p01i_sum = morning_df['p01i'].sum()

    # Return feature dictionary
    features = {
        'temp_max_so_far': temp_max_so_far,
        'temp_min_morning': temp_min_morning,
        'temp_mean_morning': temp_mean_morning,
        'temp_std_morning': temp_std_morning,
        'num_obs_morning': num_obs_morning,
        'temp_trend': temp_trend,
        'dwpf_mean': dwpf_mean,
        'dwpf_min': dwpf_min,
        'dwpf_max': dwpf_max,
        'sknt_mean': sknt_mean,
        'sknt_max': sknt_max,
        'relh_mean': relh_mean,
        'p01i_sum': p01i_sum,
    }

    print(f"✓ Collected {num_obs_morning} observations")
    print(f"  Temperature range: {temp_min_morning:.1f}°F to {temp_max_so_far:.1f}°F")
    print(f"  Latest observation: {morning_df['valid'].max()}")

    return features

# Usage
try:
    features = get_prediction_features()
    print("\nFeatures for model:")
    for key, value in features.items():
        print(f"  {key}: {value:.2f}")
except Exception as e:
    print(f"Error: {e}")
```

---

## Parameter Reference

### Required Parameters

| Parameter             | Type   | Description                | Example        |
| --------------------- | ------ | -------------------------- | -------------- |
| `station`             | string | 4-letter ICAO station code | `KDEN`         |
| `year1, month1, day1` | int    | Start date components      | `2025, 11, 28` |
| `year2, month2, day2` | int    | End date components        | `2025, 11, 28` |

### Data Selection

| Parameter     | Values               | Description                           |
| ------------- | -------------------- | ------------------------------------- |
| `data`        | comma-separated list | Variables to include (see list above) |
| `report_type` | `1` and/or `2`       | 1=Routine hourly, 2=Special 5-min     |

### Format Options

| Parameter | Recommended Value | Description                        |
| --------- | ----------------- | ---------------------------------- |
| `format`  | `onlycomma`       | CSV without metadata (cleanest)    |
| `tz`      | `America/Denver`  | Timezone for timestamps            |
| `latlon`  | `no`              | Don't include lat/lon in output    |
| `missing` | `M`               | Character for missing data         |
| `trace`   | `T`               | Character for trace precipitation  |
| `direct`  | `no`              | Return data (don't force download) |

---

## Tips & Best Practices

### 1. **Data Freshness**

- Observations typically available within 5-15 minutes
- For "latest" data, query the last 6 hours and take the most recent

### 2. **Rate Limiting**

- IEM is free and generous, but be respectful
- Don't query more frequently than every 5-10 minutes
- Cache results when possible

### 3. **Missing Data**

- ASOS stations occasionally have gaps
- Check for `'M'` values in CSV (missing)
- Use `.dropna()` in pandas to filter

### 4. **Report Types**

- `report_type=1` → Hourly routine reports (every hour on the hour)
- `report_type=2` → Special reports (triggered by significant changes)
- Include both for maximum data density

### 5. **Timezone Handling**

- Always use `tz=America/Denver` for KDEN (handles MST/MDT automatically)
- IEM returns timestamps in the requested timezone
- This avoids DST confusion

### 6. **Date Ranges**

- For single day: set start_date = end_date
- For "today so far": set both to today's date
- Maximum range depends on data volume (typically ~1 year OK)

### 7. **Error Handling**

```python
try:
    response = requests.get(url, timeout=30)
    response.raise_for_status()
except requests.exceptions.Timeout:
    print("Request timed out - try again")
except requests.exceptions.HTTPError as e:
    print(f"HTTP error: {e}")
except Exception as e:
    print(f"Unexpected error: {e}")
```

---

## Testing Your API Call

### Quick Test in Browser

1. Copy this URL:

```
https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?station=KDEN&data=tmpf&year1=2025&month1=11&day1=28&year2=2025&month2=11&day2=28&tz=America/Denver&format=onlycomma&report_type=1
```

2. Replace the date with today's date
3. Paste in browser - you should see CSV output

### Quick Test in Terminal

```bash
# Get today's observations
curl "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?station=KDEN&data=tmpf,dwpf&year1=2025&month1=11&day1=28&year2=2025&month2=11&day2=28&tz=America/Denver&format=onlycomma&report_type=1&report_type=2"
```

### Quick Test in Python

```python
import requests

url = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?station=KDEN&data=tmpf&year1=2025&month1=11&day1=28&year2=2025&month2=11&day2=28&tz=America/Denver&format=onlycomma&report_type=1"

response = requests.get(url)
print(response.text[:500])  # Print first 500 characters
```

---

## Troubleshooting

### Problem: Empty Response

- **Cause:** Date is in the future or too far in past
- **Solution:** Check your date parameters

### Problem: "M" Values Everywhere

- **Cause:** Station was offline or sensor malfunction
- **Solution:** Query a wider time window or adjacent dates

### Problem: Timeout Errors

- **Cause:** Large date range or server busy
- **Solution:** Reduce date range, increase timeout, retry

### Problem: Wrong Timezone

- **Cause:** Not specifying `tz=America/Denver`
- **Solution:** Always include timezone parameter

---

## Alternative: IEM Daily Summary API

For **daily highs/lows** (not intraday), use the daily summary API:

```
https://mesonet.agron.iastate.edu/cgi-bin/request/daily.py?station=DEN&year1=2025&month1=11&day1=25&year2=2025&month2=11&day2=28&format=onlycomma
```

Note: Station code is `DEN` (not `KDEN`) for daily summaries.

---

## Next Steps

1. **Test the API** - Run one of the examples above
2. **Integrate into your workflow** - Use the production example
3. **Schedule regular fetches** - Run at noon daily for predictions
4. **Monitor data quality** - Log missing values and gaps

For more info: https://mesonet.agron.iastate.edu/request/download.phtml

