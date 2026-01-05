1. Integrate with hourly data and calculate offsets
2. Use wethr.net data because that shit is exactly what I am using (and provide decimal values as well) - third party api so not that reliable and only gores back 1 year. (02/06/2024)

- can try (because it provides decimal values and is more accurate than IEM kden_timeseries_25yr) - some of the 5 minute observations are very off and see if one year of data is enough

- also can use wethr.net data and see what the chances of it resolving to the lower or higher band if its in the middle (like 64.4 many times, is that 64 or 65 more often, and im sure it dependso nthe number of 64.4 observations) - like today it hit 66.2 like 8 times and it ended up being 67. versus one time it it 61.8 like 2 times and it ended up being 61.

- can also confirm the forecast data taht is in the historical-api for many days in the past - is that the latest forecast or the earliest forecast (because forecasts change and update!)

3. Integrate current weather conditions + hourly weather prior to the temperature I'm trying to predict
4. Use other weather (accuweather, openmeteo, to help predict NSF weather) (trends amongst different weather sources)

5. Instead of cutoff at 12pm, we can cut off at 2pm (more data and recent observations, high doesnt reach until later)
6. We can predict the time of day at which the high hits given that we have NWS observations all the way back with IEM dataset. (use the 1 minute data)
7. Can collect and train on more than just the last 3 years of data...?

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

7. Pass each observation of the last 12 hours of the day and the forecasts for each of those 12 hours of that day and have the model use the learned delta and have it reason whether to lower or raise the predicted high temp (because right now it's very forecast dependent)

8. Integrate the IEM 1 minute dataset in. It's not being used at the moment.

9. A model that pulls weather observation data every hour and adjusts the bets accordingly. so much fluctuation and data the few hours before the high of the day hits so to model the high more accurately given ~3 hours prior data should be easier
