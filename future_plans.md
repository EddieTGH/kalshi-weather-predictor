1. Integrate current weather conditions + hourly weather prior to the temperature I'm trying to predict
2. Use other weather (accuweather, openmeteo, to help predict NSF weather) (trends amongst different weather sources)

3. Instead of cutoff at 12pm, we can cut off at 2pm (more data and recent observations, high doesnt reach until later)
4. We can predict the time of day at which the high hits given that we have NWS observations all the way back with IEM dataset.
5. Can collect and train on more than just the last 3 years of data...?

5.5 QOL: Check the data fetched from features of predict and make sure they're right.

6. We only use forecasts from OpenMETEO, not NOAA/NWS (which is available, but not from a long time ago). Can we integrate other forecasts that have current + historical (past 3 years, etc.)?

⏺ Excellent news! The test results show:

📊 Data Availability Results

1. IEM Time Series Data (hourly observations)

- ✅ Available from 1995 onwards (when KDEN opened)
- ✅ You can collect 20+ years of hourly weather data
- ✅ Includes: temperature, dewpoint, wind, humidity,
  precipitation

2. OpenMeteo Historical Forecasts

- ✅ Available from at least 2020 onwards (5+ years!)
- ✅ Much more than the 3 years you're currently using
- ✅ Includes multi-model forecasts (GFS, ICON, GEM)

🎯 Your Current Bottleneck

You're only collecting 3 years of data because of line
60 in collect_and_prepare_nws_data.py:
df_timeseries = iem.fetch_multi_year(years=3,
chunk_months=3)

💡 Recommendations

Option 1: Maximize forecast-enhanced model (5 years)

- Change years=3 to years=5 in the collection script
- This gives you 5 years of data with all features
  (2020-2025)
- Best balance of historical data + forecast features

Option 2: Very long history without forecasts (20
years)

- Use the NWS model (no forecasts) with 20 years of
  data
- More data but no forecast features

Option 3: Hybrid approach

- Train primary model on 5 years with forecasts
- Train secondary model on 20 years without forecasts
- Use ensemble of both

Would you like me to update the collection script to
fetch 5-10 years instead of 3 years? This would give
you significantly more training data with all the
forecast features intact.
