"""
Prediction Script

Load a trained model and make predictions on new data.

Usage:
    python predict.py --model outputs/XGBoost_20250120.pkl --date 2025-01-25
"""

import pandas as pd
import argparse
from datetime import datetime, timedelta
from typing import Optional

from feature_engineering import FeatureEngineer
from models.xgboost_model import XGBoostModel
from collect_data import DataCollector


class WeatherPredictor:
    """
    Make temperature predictions using a trained model.
    """

    def __init__(self, model_path: str):
        """
        Initialize predictor with a trained model.

        Args:
            model_path: Path to saved model file
        """
        self.model_path = model_path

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
        return df

    def predict_for_date(
        self,
        target_date: str,
        historical_data: pd.DataFrame
    ) -> float:
        """
        Predict temperature for a specific date.

        Args:
            target_date: Date to predict in 'YYYY-MM-DD' format
            historical_data: DataFrame with historical weather data

        Returns:
            Predicted temperature
        """
        target_dt = pd.to_datetime(target_date)

        # Need data up to day before target date for lagged/rolling features
        # Create a row for target date with NaN values
        target_row = pd.DataFrame({
            'date': [target_dt],
            'TMAX': [None],
            'TMIN': [None],
            'TAVG': [None],
            'SNOW': [None],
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
        start_date: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Predict temperature for next N days.

        Args:
            n_days: Number of days to predict
            historical_data: DataFrame with historical weather data
            start_date: Start date for predictions (default: tomorrow)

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
                prediction = self.predict_for_date(pred_date_str, historical_data)
                predictions.append({
                    'date': pred_date_str,
                    'predicted_TMAX': prediction
                })
                print(f"{pred_date_str}: {prediction:.2f}°F")
            except Exception as e:
                print(f"Error predicting for {pred_date_str}: {e}")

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

    args = parser.parse_args()

    # Initialize predictor
    predictor = WeatherPredictor(model_path=args.model)

    # Load historical data
    historical_data = predictor.load_historical_data(args.data)

    print("\n" + "=" * 50)
    print("Weather Temperature Prediction")
    print("=" * 50)

    # Make predictions
    if args.date:
        # Single date prediction
        prediction = predictor.predict_for_date(args.date, historical_data)
        print(f"\nPredicted TMAX for {args.date}: {prediction:.2f}°F")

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
