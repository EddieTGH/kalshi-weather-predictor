#!/bin/bash
# Example workflow for the weather prediction pipeline
# This script demonstrates the complete process from data collection to prediction

echo "========================================"
echo "Weather Prediction Pipeline - Example"
echo "========================================"

# Step 1: Collect historical data (30 years)
echo ""
echo "Step 1: Collecting 30 years of historical data..."
echo "----------------------------------------"
python collect_data.py --years 30 --output raw_weather_data.csv

# Step 2: Train the model
echo ""
echo "Step 2: Training XGBoost model..."
echo "----------------------------------------"
python train.py \
    --data data/raw_weather_data.csv \
    --model xgboost \
    --target TMAX \
    --train-end-year 2018 \
    --val-end-year 2019 \
    --output-dir outputs

# Step 3: Make predictions
# Note: You'll need to update the model path with the actual timestamp
echo ""
echo "Step 3: Making predictions..."
echo "----------------------------------------"
echo "To make predictions, run:"
echo "  python predict.py --model outputs/XGBoost_TIMESTAMP.pkl --date 2025-01-25"
echo "  python predict.py --model outputs/XGBoost_TIMESTAMP.pkl --n-days 7"

echo ""
echo "========================================"
echo "Pipeline complete!"
echo "========================================"
