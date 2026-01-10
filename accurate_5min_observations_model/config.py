"""
Configuration file for 5-Minute Observation Model

Contains credentials, API settings, and model parameters.
Update WETHR_NET_TOKEN and WETHR_NET_COOKIE with your credentials.
"""

# ================================================================
# WETHR.NET API CREDENTIALS (hardcoded as requested)
# ================================================================
WETHR_NET_TOKEN = "c8403bad2f3971790fad60c7fc43f58614420d8d310303439e627aab628093f0"
WETHR_NET_COOKIE = "_ga=GA1.1.1842306935.1765743591; _gcl_au=1.1.1715227743.1765743591; PHPSESSID=ca1aa35b8b9d0e63f0b4e9c35a84156f; remember_me=87793a93d324c3192e4924b42ca9b255%3A8b978899f9a184ddf43f6b7d47783dda478a60ff2e9c8b82d6756e420afcd8db; _ga_HPRQCQ0C40=GS2.1.s1768022706$o56$g1$t1768022710$j56$l0$h0"
WETHR_NET_BASE_URL = "https://wethr.net/marketv2.php"

# ================================================================
# LOCATION SETTINGS (Denver International Airport)
# ================================================================
STATION_ID = "KDEN"
LATITUDE = 39.8561
LONGITUDE = -104.6737

# ================================================================
# DATE RANGE
# ================================================================
TRAINING_START_DATE = "2025-01-20"
TRAINING_END_DATE = "2026-01-04"

# ================================================================
# MODEL PARAMETERS
# ================================================================
DEFAULT_CUTOFF_HOUR = 12  # Noon MST - when prediction is made
MIN_OBSERVATIONS_PER_DAY = 280  # Flag days with < 280 5-min observations as incomplete

# Baseline model for lag adjustment calculations
# Options: "ensemble_temp_mean", "gfs_hrrr_temp", "ncep_nbm_conus_temp", "gfs_seamless_temp"
BASELINE_MODEL_FOR_LAGS = "ensemble_temp_mean" 

# Lag intervals to calculate (N observations back from cutoff)
LAG_INTERVALS = [1, 3, 5, 10, 20, 50]

# ================================================================
# OPENMETEO FORECAST MODELS
# ================================================================
OPENMETEO_MODELS = [
    'gfs_hrrr',          # Designed for nowcasting (hourly updates)
    'ncep_nbm_conus',    # Statistical blend of models (hourly updates)
    'gfs_seamless',      # Best Available GFS (6-hour updates)
]

# ================================================================
# FILE PATHS
# ================================================================
RAW_WEATHER_DATA_PATH = "../data/raw_weather_data.csv"
OUTPUT_DIR = "data/"
MODEL_OUTPUT_DIR = "outputs_12hr/"

# ================================================================
# XGBOOST HYPERPARAMETERS
# ================================================================
XGBOOST_PARAMS = {
    'n_estimators': 200,
    'max_depth': 6,
    'learning_rate': 0.05,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'random_state': 42
}
