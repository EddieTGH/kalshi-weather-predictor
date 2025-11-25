"""
Prediction Script

Load a trained model and make predictions on new data.

Automatically updates weather data before making predictions to ensure
the most recent historical data is available.

Usage:
    python predict.py --model outputs/XGBoost_20250120.pkl --date 2025-01-25
    python predict.py --model outputs/XGBoost_20250120.pkl --n-days 7
    python predict.py --model outputs/XGBoost_20250120.pkl --date 2025-01-25 --no-update
"""

import pandas as pd
import argparse
import os
import sys
from datetime import datetime, timedelta
from typing import Optional

from feature_engineering import FeatureEngineer
from models.xgboost_model import XGBoostModel
from collect_data import DataCollector
from weather_forecasts import WeatherForecastAggregator


class WeatherPredictor:
    """
    Make temperature predictions using a trained model.

    Automatically ensures weather data is up-to-date before making predictions.
    """

    def __init__(self, model_path: str, auto_update: bool = True):
        """
        Initialize predictor with a trained model.

        Args:
            model_path: Path to saved model file
            auto_update: If True, automatically update weather data before predictions
        """
        self.model_path = model_path
        self.auto_update = auto_update

        # Load model
        self.model = XGBoostModel()
        self.model.load_model(model_path)

        # Initialize feature engineer (will need to fit on historical data)
        self.feature_engineer = FeatureEngineer(target_column="TMAX")

    def load_historical_data(self, data_path: str = "data/raw_weather_data.csv") -> pd.DataFrame:
        """
        Load historical weather data needed for feature engineering.

        Args:
            data_path: Path to historical data CSV

        Returns:
            DataFrame with historical data
        """
        print(f"Loading historical data from: {data_path}")
        df = pd.read_csv(data_path)
        df['date'] = pd.to_datetime(df['date'])
        # Add year column for compatibility with trained models
        df['year'] = df['date'].dt.year
        return df

    def check_data_freshness(self, data_path: str = "data/raw_weather_data.csv") -> dict:
        """
        Check how up-to-date the weather data is.

        Args:
            data_path: Path to weather data CSV

        Returns:
            Dictionary with 'last_date', 'today', 'days_behind', 'is_fresh'
        """
        if not os.path.exists(data_path):
            return {
                'last_date': None,
                'today': datetime.now().date(),
                'days_behind': 999,
                'is_fresh': False
            }

        df = pd.read_csv(data_path)
        df['date'] = pd.to_datetime(df['date'])
        last_date = df['date'].max().date()
        today = datetime.now().date()
        yesterday = today - timedelta(days=1)
        days_behind = (today - last_date).days

        return {
            'last_date': last_date,
            'today': today,
            'yesterday': yesterday,
            'days_behind': days_behind,
            'is_fresh': last_date >= yesterday
        }

    def update_weather_data(self, data_path: str = "data/raw_weather_data.csv"):
        """
        Update weather data by fetching latest data from NOAA.

        Args:
            data_path: Path to weather data CSV
        """
        print("\n" + "="*60)
        print("UPDATING WEATHER DATA")
        print("="*60)

        freshness = self.check_data_freshness(data_path)

        if freshness['is_fresh']:
            print(f"✓ Data is already up-to-date (latest: {freshness['last_date']})")
            return

        print(f"Data is {freshness['days_behind']} day(s) behind.")
        print(f"Latest data: {freshness['last_date']}")
        print(f"Today: {freshness['today']}")
        print("\nFetching latest weather data from NOAA...")

        try:
            collector = DataCollector()
            collector.update_existing_data(
                filename=os.path.basename(data_path)
            )
            print("✓ Weather data updated successfully!")
        except Exception as e:
            print(f"⚠ Warning: Could not update weather data: {e}")
            print("Proceeding with existing data, but predictions may be less accurate.")

    def validate_data_for_prediction(
        self,
        target_date: str,
        historical_data: pd.DataFrame,
        strict: bool = True
    ) -> dict:
        """
        Validate that we have sufficient historical data to make an accurate prediction.

        Args:
            target_date: Date we want to predict (YYYY-MM-DD)
            historical_data: Available historical data
            strict: If True, require data up to day before target. If False, just warn.

        Returns:
            Dictionary with validation results

        Raises:
            ValueError: If strict=True and required data is missing
        """
        target_dt = pd.to_datetime(target_date)
        target_date_obj = target_dt.date()
        today = datetime.now().date()

        # Get last date in historical data
        last_data_date = historical_data['date'].max().date()

        # Check if target is in the future
        is_future = target_date_obj > today

        # For accurate predictions, we need data up to the day BEFORE target
        required_date = target_date_obj - timedelta(days=1)
        days_missing = (required_date - last_data_date).days
        has_required_data = last_data_date >= required_date

        validation = {
            'target_date': target_date_obj,
            'is_future': is_future,
            'last_data_date': last_data_date,
            'required_date': required_date,
            'days_missing': max(0, days_missing),
            'has_required_data': has_required_data,
            'can_predict': True  # Will be set to False if critical issues
        }

        # Print status
        print("\n" + "="*60)
        print("DATA VALIDATION FOR PREDICTION")
        print("="*60)
        print(f"Target date: {target_date_obj}")
        print(f"Is future date: {'Yes' if is_future else 'No'}")
        print(f"Latest data available: {last_data_date}")
        print(f"Required data up to: {required_date}")

        if has_required_data:
            print("✓ Sufficient historical data available")
        else:
            print(f"⚠ MISSING DATA: Need {days_missing} more day(s) of data")
            print(f"  Last available: {last_data_date}")
            print(f"  Need up to: {required_date}")

            if strict:
                validation['can_predict'] = False
                error_msg = (
                    f"\n{'='*60}\n"
                    f"ERROR: Insufficient data for accurate prediction!\n"
                    f"{'='*60}\n"
                    f"Target date: {target_date_obj}\n"
                    f"Latest data: {last_data_date}\n"
                    f"Missing: {days_missing} day(s) of data\n\n"
                    f"To make accurate predictions, the model needs:\n"
                    f"  - TMAX_lag_1: Temperature from {required_date} (day before)\n"
                    f"  - TMAX_lag_2: Temperature from {required_date - timedelta(days=1)}\n"
                    f"  - Rolling averages: Last 7/14/30 days of data\n\n"
                    f"Solutions:\n"
                    f"  1. Wait until {required_date} data is available from NOAA\n"
                    f"  2. Run: python collect_data.py --update\n"
                    f"  3. Choose an earlier prediction date\n"
                    f"{'='*60}"
                )
                raise ValueError(error_msg)
            else:
                print("\n⚠ WARNING: Prediction will be less accurate without recent data!")
                print("  Missing lag features will be filled with estimates.")

        print("="*60)

        return validation

    def predict_for_date(
        self,
        target_date: str,
        historical_data: pd.DataFrame,
        validate: bool = True
    ) -> float:
        """
        Predict temperature for a specific date.

        Args:
            target_date: Date to predict in 'YYYY-MM-DD' format
            historical_data: DataFrame with historical weather data
            validate: If True, validate data availability before prediction

        Returns:
            Predicted temperature
        """
        # Validate data if requested
        if validate:
            self.validate_data_for_prediction(target_date, historical_data, strict=True)

        target_dt = pd.to_datetime(target_date)

        # Need data up to day before target date for lagged/rolling features
        # Create a row for target date with NaN values
        # Note: TAVG and SNOW are dropped by preprocessing, so don't include them
        target_row = pd.DataFrame({
            'date': [target_dt],
            'year': [target_dt.year],
            'TMAX': [None],  # This is what we're predicting
            'TMIN': [None],
            'PRCP': [None],
            'AWND': [None]
        })

        # Combine with historical data
        combined_df = pd.concat([historical_data, target_row], ignore_index=True)
        combined_df = combined_df.sort_values('date').reset_index(drop=True)

        # Engineer features
        # First fit on historical data (excluding target row)
        hist_only = combined_df[combined_df['date'] < target_dt].copy()
        self.feature_engineer.fit_transform(hist_only)

        # Now transform the full dataset including target date
        features_df = self.feature_engineer.transform(combined_df)

        # Get features for target date
        target_features = features_df[features_df['date'] == target_dt]

        if len(target_features) == 0:
            raise ValueError(f"Could not create features for date: {target_date}")

        # Extract feature matrix
        X = target_features[self.feature_engineer.feature_columns]

        # Handle any NaN values (shouldn't happen with proper historical data)
        if X.isna().any().any():
            print("Warning: Some features are NaN. Filling with 0.")
            X = X.fillna(0)

        # Make prediction
        prediction = self.model.predict(X)[0]

        return prediction

    def predict_next_n_days(
        self,
        n_days: int,
        historical_data: pd.DataFrame,
        start_date: Optional[str] = None,
        validate: bool = True
    ) -> pd.DataFrame:
        """
        Predict temperature for next N days.

        Args:
            n_days: Number of days to predict
            historical_data: DataFrame with historical weather data
            start_date: Start date for predictions (default: tomorrow)
            validate: If True, validate data for the first prediction date

        Returns:
            DataFrame with dates and predictions
        """
        if start_date is None:
            # Start from tomorrow
            start_dt = datetime.now() + timedelta(days=1)
        else:
            start_dt = pd.to_datetime(start_date)

        predictions = []

        for i in range(n_days):
            pred_date = start_dt + timedelta(days=i)
            pred_date_str = pred_date.strftime("%Y-%m-%d")

            try:
                # Only validate the first prediction (rest will compound errors)
                should_validate = validate and i == 0
                prediction = self.predict_for_date(
                    pred_date_str,
                    historical_data,
                    validate=should_validate
                )
                predictions.append({
                    'date': pred_date_str,
                    'predicted_TMAX': prediction
                })
                print(f"{pred_date_str}: {prediction:.2f}°F")
            except Exception as e:
                print(f"Error predicting for {pred_date_str}: {e}")
                break  # Stop if we hit an error

        return pd.DataFrame(predictions)


def main():
    """Main entry point for prediction script."""
    parser = argparse.ArgumentParser(
        description="Make temperature predictions using trained model"
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to trained model file"
    )
    parser.add_argument(
        "--data",
        type=str,
        default="data/raw_weather_data.csv",
        help="Path to historical weather data"
    )
    parser.add_argument(
        "--date",
        type=str,
        help="Single date to predict (YYYY-MM-DD)"
    )
    parser.add_argument(
        "--n-days",
        type=int,
        help="Number of days to predict starting from tomorrow"
    )
    parser.add_argument(
        "--no-update",
        action="store_true",
        help="Skip automatic weather data update (use existing data)"
    )

    args = parser.parse_args()

    # Initialize predictor
    auto_update = not args.no_update
    predictor = WeatherPredictor(model_path=args.model, auto_update=auto_update)

    # Auto-update weather data if enabled
    if predictor.auto_update:
        predictor.update_weather_data(args.data)

    # Load historical data (possibly updated)
    historical_data = predictor.load_historical_data(args.data)

    print("\n" + "=" * 50)
    print("Weather Temperature Prediction")
    print("=" * 50)

    # Make predictions
    if args.date:
        # Single date prediction
        prediction = predictor.predict_for_date(args.date, historical_data)
        print(f"\n🤖 MODEL PREDICTION")
        print(f"{'─'*50}")
        print(f"Predicted TMAX for {args.date}: {prediction:.2f}°F")

        # Fetch expert weather forecasts
        print(f"\n{'='*70}")
        print("FETCHING EXPERT WEATHER FORECASTS")
        print(f"{'='*70}")

        forecast_aggregator = WeatherForecastAggregator()
        expert_forecasts = forecast_aggregator.get_all_forecasts(args.date)
        forecast_aggregator.print_forecast_summary(args.date, expert_forecasts)

        # Compare model prediction with expert forecasts
        print(f"\n{'='*70}")
        print("COMPARISON: MODEL vs EXPERT FORECASTS")
        print(f"{'='*70}")
        print(f"🤖 Your Model: {prediction:.2f}°F")

        for source_name, forecast in expert_forecasts.items():
            max_temp = forecast.get('max_temperature')
            if max_temp is not None:
                difference = prediction - max_temp
                print(f"📍 {source_name}: {max_temp:.2f}°F (diff: {difference:+.2f}°F)")
            else:
                print(f"📍 {source_name}: N/A")
        print(f"{'='*70}")

    elif args.n_days:
        # Multi-day prediction
        print(f"\nPredicting next {args.n_days} days:\n")
        predictions_df = predictor.predict_next_n_days(
            args.n_days,
            historical_data
        )

        # Save predictions
        output_path = f"outputs/predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        predictions_df.to_csv(output_path, index=False)
        print(f"\nPredictions saved to: {output_path}")

    else:
        print("Error: Must specify either --date or --n-days")
        parser.print_help()

    print("=" * 50)


if __name__ == "__main__":
    main()
