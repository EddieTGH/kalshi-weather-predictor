"""
Feature Engineering Pipeline

This module transforms raw weather data into features for ML models.
Designed to be modular and adaptable - easy to add/remove features.

Features created:
- Temporal: day_of_year, month, week_of_year
- Historical: statistics for same day in previous years
- Lagged: yesterday's weather, 2-3 days ago
- Rolling: moving averages and standard deviations
- Recent trends: last 7 days of weather metrics
"""

import pandas as pd
import numpy as np
from typing import List, Optional, Dict
from datetime import timedelta


class FeatureEngineer:
    """
    Feature engineering pipeline for weather prediction.

    This class is designed to be flexible - you can easily add new features
    by creating new methods and calling them in create_features().
    """

    def __init__(self, target_column: str = "TMAX"):
        """
        Initialize the feature engineer.

        Args:
            target_column: The column to predict (default: 'TMAX')
        """
        self.target_column = target_column
        self.feature_columns = []  # Will be populated during fit
        self.is_fitted = False

    def create_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create time-based features from date.

        Args:
            df: DataFrame with 'date' column

        Returns:
            DataFrame with added temporal features
        """
        df = df.copy()

        # Ensure date is datetime
        df['date'] = pd.to_datetime(df['date'])

        # Extract temporal features
        df['day_of_year'] = df['date'].dt.dayofyear
        df['month'] = df['date'].dt.month
        df['week_of_year'] = df['date'].dt.isocalendar().week
        df['day_of_week'] = df['date'].dt.dayofweek

        # Cyclical encoding for day_of_year (captures seasonality better)
        df['day_of_year_sin'] = np.sin(2 * np.pi * df['day_of_year'] / 365.25)
        df['day_of_year_cos'] = np.cos(2 * np.pi * df['day_of_year'] / 365.25)

        return df

    def create_historical_features(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Create features based on historical statistics for the same day of year.

        For each day, calculate statistics (mean, std, min, max) of that day
        across all previous years in the dataset.

        Args:
            df: DataFrame with date and weather columns
            columns: Columns to create historical features for
                    (default: ['TMAX', 'TMIN'])

        Returns:
            DataFrame with added historical features
        """
        df = df.copy()
        df['date'] = pd.to_datetime(df['date'])

        if columns is None:
            columns = ['TMAX', 'TMIN']

        for col in columns:
            if col not in df.columns:
                continue

            # Group by day_of_year and calculate statistics
            historical_stats = df.groupby('day_of_year')[col].agg([
                ('mean', 'mean'),
                ('std', 'std'),
                ('min', 'min'),
                ('max', 'max')
            ]).reset_index()

            # Rename columns
            historical_stats.columns = [
                'day_of_year',
                f'{col}_historical_mean',
                f'{col}_historical_std',
                f'{col}_historical_min',
                f'{col}_historical_max'
            ]

            # Merge back to main dataframe
            df = df.merge(historical_stats, on='day_of_year', how='left')

        return df

    def create_lagged_features(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
        lags: Optional[List[int]] = None
    ) -> pd.DataFrame:
        """
        Create lagged features (values from previous days).

        Args:
            df: DataFrame with date and weather columns
            columns: Columns to create lagged features for
                    (default: ['TMAX', 'TMIN', 'PRCP', 'SNOW'])
            lags: List of lag days (default: [1, 2, 3])

        Returns:
            DataFrame with added lagged features
        """
        df = df.copy()
        df = df.sort_values('date').reset_index(drop=True)

        if columns is None:
            columns = ['TMAX', 'TMIN', 'PRCP', 'SNOW']

        if lags is None:
            lags = [1, 2, 3]

        for col in columns:
            if col not in df.columns:
                continue

            for lag in lags:
                df[f'{col}_lag_{lag}'] = df[col].shift(lag)

        return df

    def create_rolling_features(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
        windows: Optional[List[int]] = None
    ) -> pd.DataFrame:
        """
        Create rolling window statistics (moving averages, std).

        Args:
            df: DataFrame with date and weather columns
            columns: Columns to create rolling features for
                    (default: ['TMAX', 'TMIN', 'PRCP'])
            windows: List of rolling window sizes in days
                    (default: [7, 14, 30])

        Returns:
            DataFrame with added rolling features
        """
        df = df.copy()
        df = df.sort_values('date').reset_index(drop=True)

        if columns is None:
            columns = ['TMAX', 'TMIN', 'PRCP']

        if windows is None:
            windows = [7, 14, 30]

        for col in columns:
            if col not in df.columns:
                continue

            for window in windows:
                # Rolling mean
                df[f'{col}_rolling_mean_{window}d'] = (
                    df[col].shift(1).rolling(window=window, min_periods=1).mean()
                )

                # Rolling std
                df[f'{col}_rolling_std_{window}d'] = (
                    df[col].shift(1).rolling(window=window, min_periods=1).std()
                )

        return df

    def create_trend_features(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
        lookback: int = 7
    ) -> pd.DataFrame:
        """
        Create features capturing recent trends (last N days).

        Args:
            df: DataFrame with date and weather columns
            columns: Columns to create trend features for
                    (default: ['TMAX', 'TMIN', 'AWND'])
            lookback: Number of days to look back (default: 7)

        Returns:
            DataFrame with added trend features
        """
        df = df.copy()
        df = df.sort_values('date').reset_index(drop=True)

        if columns is None:
            columns = ['TMAX', 'TMIN', 'AWND']

        for col in columns:
            if col not in df.columns:
                continue

            # Temperature change over last N days
            df[f'{col}_change_{lookback}d'] = (
                df[col].shift(1) - df[col].shift(lookback)
            )

            # Min and max over last N days
            df[f'{col}_min_{lookback}d'] = (
                df[col].shift(1).rolling(window=lookback, min_periods=1).min()
            )
            df[f'{col}_max_{lookback}d'] = (
                df[col].shift(1).rolling(window=lookback, min_periods=1).max()
            )

        return df

    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create all features.

        This is the main method that orchestrates all feature creation.
        To add/remove features, modify the method calls here.

        Args:
            df: Raw DataFrame with date and weather columns

        Returns:
            DataFrame with all engineered features
        """
        print("Creating features...")

        # Start with a copy
        df = df.copy()

        # 1. Temporal features
        print("  - Temporal features")
        df = self.create_temporal_features(df)

        # 2. Historical features (same day in previous years)
        print("  - Historical features")
        df = self.create_historical_features(df, columns=['TMAX', 'TMIN'])

        # 3. Lagged features (yesterday, 2-3 days ago)
        print("  - Lagged features")
        df = self.create_lagged_features(
            df,
            columns=['TMAX', 'TMIN', 'PRCP', 'SNOW', 'AWND'],
            lags=[1, 2, 3]
        )

        # 4. Rolling window features
        print("  - Rolling features")
        df = self.create_rolling_features(
            df,
            columns=['TMAX', 'TMIN', 'PRCP', 'AWND'],
            windows=[7, 14, 30]
        )

        # 5. Trend features
        print("  - Trend features")
        df = self.create_trend_features(
            df,
            columns=['TMAX', 'TMIN', 'AWND'],
            lookback=7
        )

        return df

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fit the feature engineer and transform the data.

        Use this on training data to learn feature columns.

        Args:
            df: Raw DataFrame

        Returns:
            Transformed DataFrame with features
        """
        # Create features
        df_transformed = self.create_features(df)

        # Remove rows with NaN in target column
        df_transformed = df_transformed.dropna(subset=[self.target_column])

        # Store feature columns (exclude date and target)
        self.feature_columns = [
            col for col in df_transformed.columns
            if col not in ['date', self.target_column]
        ]

        self.is_fitted = True

        print(f"\nTotal features created: {len(self.feature_columns)}")
        print(f"Rows after feature engineering: {len(df_transformed)}")

        return df_transformed

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform new data using the fitted feature engineer.

        Use this on validation/test data.

        Args:
            df: Raw DataFrame

        Returns:
            Transformed DataFrame with features
        """
        if not self.is_fitted:
            raise ValueError("FeatureEngineer must be fitted before transform(). Use fit_transform() first.")

        # Create features
        df_transformed = self.create_features(df)

        return df_transformed

    def get_feature_matrix(self, df: pd.DataFrame) -> tuple:
        """
        Extract feature matrix X and target vector y.

        Args:
            df: Transformed DataFrame

        Returns:
            Tuple of (X, y) where X is feature matrix and y is target vector
        """
        # Remove rows with any NaN values
        df_clean = df.dropna()

        X = df_clean[self.feature_columns]
        y = df_clean[self.target_column]

        return X, y


# Example usage
if __name__ == "__main__":
    # Load sample data
    df = pd.read_csv("data/raw_weather_data.csv")

    # Initialize feature engineer
    fe = FeatureEngineer(target_column="TMAX")

    # Create features
    df_features = fe.fit_transform(df)

    # Get feature matrix
    X, y = fe.get_feature_matrix(df_features)

    print(f"\nFeature matrix shape: {X.shape}")
    print(f"Target vector shape: {y.shape}")
    print(f"\nFirst 5 feature names:")
    print(fe.feature_columns[:5])
