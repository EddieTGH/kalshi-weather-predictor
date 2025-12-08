================================================================================
NWS TIME SERIES MODEL TRAINING
================================================================================

================================================================================
STEP 1: Loading Training Data
================================================================================

Loading: data/nws_training_data.csv
Loaded 1,088 days
Columns: 25

================================================================================
STEP 2: Defining Features and Target
================================================================================

Features available: 13/13

Target variable: TMAX
Features being used (13):

1.  temp_max_so_far
2.  temp_min_morning
3.  temp_mean_morning
4.  temp_std_morning
5.  temp_trend
6.  num_obs_morning
7.  day_of_year_sin
8.  day_of_year_cos
9.  month_sin
10. month_cos
11. tmax_lag_1d
12. tmax_lag_2d
13. tmax_lag_3d

================================================================================
STEP 3: Preparing Data
================================================================================

Initial data shape: (1088, 13)

Missing values in target (TMAX): 0

Missing values in features:
tmax_lag_1d: 1 (0.1%)
tmax_lag_2d: 2 (0.2%)
tmax_lag_3d: 3 (0.3%)

After removing missing values: (1085, 13)
Removed 3 rows

================================================================================
STEP 4: Creating Train/Test Split
================================================================================

Train set: 868 days
Date range: 2022-11-29 to 2025-04-14

Test set: 217 days
Date range: 2025-04-15 to 2025-11-25

================================================================================
STEP 5: Training XGBoost Model
================================================================================

Initializing XGBoost model...
Training...

Training XGBoost...

XGBoost training complete!
✓ Training complete!

================================================================================
STEP 6: Evaluating Model Performance
================================================================================

Train Set Performance:
MAE: 0.61°F
RMSE: 0.84°F
R²: 0.9984
Mean Error: -0.00°F
Underestimates: 401 (46.2%)
Overestimates: 467 (53.8%)

Test Set Performance:
MAE: 2.59°F
RMSE: 3.47°F
R²: 0.9319
Mean Error: +0.67°F
Underestimates: 87 (40.1%)
Overestimates: 130 (59.9%)

================================================================================
STEP 7: Feature Importance
================================================================================

Top Features:
feature importance
temp_max_so_far 0.940709
temp_mean_morning 0.012343
day_of_year_cos 0.010953
month_cos 0.005349
temp_trend 0.004795
tmax_lag_1d 0.004510
day_of_year_sin 0.004315
tmax_lag_2d 0.004174
month_sin 0.002996
temp_std_morning 0.002515
temp_min_morning 0.002454
tmax_lag_3d 0.002448
num_obs_morning 0.002439

================================================================================
STEP 8: Saving Results
================================================================================
Model saved to: outputs/nws_model_20251128_132205.pkl

✓ Model saved: outputs/nws_model_20251128_132205.pkl
✓ Metrics saved: outputs/nws_model_metrics_20251128_132205.csv
✓ Feature importance saved: outputs/nws_model_importance_20251128_132205.csv
✓ Test predictions saved: outputs/nws_model_predictions_20251128_132205.csv

================================================================================
✓ TRAINING COMPLETE!
================================================================================

📊 Test Set Performance:
MAE: 2.59°F
RMSE: 3.47°F
R²: 0.9319

🏆 Top 3 Most Important Features:

1.  temp_max_so_far: 0.9
2.  temp_mean_morning: 0.0
3.  day_of_year_cos: 0.0

================================================================================
NEXT STEPS
================================================================================

1. Compare with your partner's model:
   Partner's MAE: 4.76°F
   Your NWS MAE: 2.59°F
   Improvement: +45.6%

2. Use for predictions:
   model = XGBoostModel()
   model.load_model('outputs/nws_model_20251128_132205.pkl')
   predictions = model.predict(your_features)

3. Analyze predictions:
   predictions_df = pd.read_csv('outputs/nws_model_predictions_20251128_132205.csv')
   # See where model performs well vs poorly

================================================================================
