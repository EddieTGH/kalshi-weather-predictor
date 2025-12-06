"""
Time Series Feature Engineering for NWS KDEN Data
Creates features from intraday temperature observations to predict daily high
"""
import pandas as pd
import numpy as np
from typing import Optional, Tuple
from datetime import datetime, time as datetime_time


class TimeSeriesFeatureEngineer:
    """
    Extracts features from NWS time series observations to predict daily high temperature.

    Key insight: Use observations from earlier in the day to predict the daily high.
    """

    def __init__(self, target_column: str = 'TMAX'):
        """
        Initialize feature engineer.

        Args:
            target_column: Name of target column (daily max temperature)
        """
        self.target_column = target_column

    @staticmethod
    def extract_time_of_day_features(df: pd.DataFrame, timestamp_col: str = 'valid') -> pd.DataFrame:
        """
        Extract time-of-day features from timestamps.

        Args:
            df: DataFrame with timestamp column
            timestamp_col: Name of timestamp column

        Returns:
            DataFrame with added time features:
            - hour: Hour of day (0-23)
            - minute: Minute of hour (0-59)
            - hour_sin, hour_cos: Cyclical encoding of hour
            - is_morning: Before noon
            - is_afternoon: 12-18
            - is_evening: After 18
        """
        df = df.copy()

        df['hour'] = df[timestamp_col].dt.hour
        df['minute'] = df[timestamp_col].dt.minute

        # Cyclical encoding of hour
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)

        # Time of day indicators
        df['is_morning'] = (df['hour'] < 12).astype(int)
        df['is_afternoon'] = ((df['hour'] >= 12) & (df['hour'] < 18)).astype(int)
        df['is_evening'] = (df['hour'] >= 18).astype(int)

        return df

    @staticmethod
    def calculate_intraday_stats(
        df: pd.DataFrame,
        date_col: str = 'date',
        temp_col: str = 'temp_f_cleaned',
        cutoff_hour: int = 12
    ) -> pd.DataFrame:
        """
        Calculate statistics from observations earlier in the day.

        For each day, computes stats from observations up to cutoff_hour.
        This simulates making a prediction partway through the day.

        Args:
            df: DataFrame with date and temperature columns
            date_col: Name of date column
            temp_col: Name of temperature column
            cutoff_hour: Only use observations before this hour (default: 12 = noon)

        Returns:
            DataFrame with daily stats:
            - temp_max_so_far: Highest temp observed up to cutoff
            - temp_min_morning: Lowest temp in morning
            - temp_mean_morning: Average temp in morning
            - temp_std_morning: Std dev of morning temps
            - temp_trend: Temperature change per hour
            - num_obs_morning: Number of observations
        """
        # Add date if not present
        if date_col not in df.columns and 'valid' in df.columns:
            df['date'] = df['valid'].dt.date

        # Add hour if not present
        if 'hour' not in df.columns:
            df = TimeSeriesFeatureEngineer.extract_time_of_day_features(df)

        # Filter to observations before cutoff
        morning_df = df[df['hour'] < cutoff_hour].copy()

        # Group by date and calculate stats
        daily_stats = morning_df.groupby(date_col).agg({
            temp_col: ['max', 'min', 'mean', 'std', 'count']
        }).reset_index()

        # Flatten column names
        daily_stats.columns = [
            date_col, 'temp_max_so_far', 'temp_min_morning',
            'temp_mean_morning', 'temp_std_morning', 'num_obs_morning'
        ]

        # Calculate temperature trend (change per hour)
        trend_data = []
        for date, group in morning_df.groupby(date_col):
            if len(group) >= 2:
                # Linear regression of temp vs hour
                hours = group['hour'].values + group['minute'].values / 60
                temps = group[temp_col].values

                # Remove NaN values
                valid_mask = ~np.isnan(temps)
                if valid_mask.sum() >= 2:
                    hours_valid = hours[valid_mask]
                    temps_valid = temps[valid_mask]

                    # Calculate slope (temp change per hour)
                    slope = np.polyfit(hours_valid, temps_valid, 1)[0]
                else:
                    slope = 0
            else:
                slope = 0

            trend_data.append({'date': date, 'temp_trend': slope})

        trend_df = pd.DataFrame(trend_data)
        daily_stats = daily_stats.merge(trend_df, on=date_col, how='left')

        return daily_stats

    @staticmethod
    def calculate_weather_variable_stats(
        df: pd.DataFrame,
        date_col: str = 'date',
        cutoff_hour: int = 12
    ) -> pd.DataFrame:
        """
        Calculate statistics for additional weather variables.

        IEM data includes:
        - dwpf: Dewpoint (°F) - humidity indicator
        - sknt: Wind speed (knots) - affects cooling
        - drct: Wind direction (degrees)
        - relh: Relative humidity (%)
        - alti: Altimeter (inches)
        - p01i: 1-hour precipitation (inches)

        Args:
            df: DataFrame with weather variable columns
            date_col: Name of date column
            cutoff_hour: Only use observations before this hour

        Returns:
            DataFrame with weather variable statistics
        """
        # Add date if not present
        if date_col not in df.columns and 'valid' in df.columns:
            df['date'] = df['valid'].dt.date

        # Add hour if not present
        if 'hour' not in df.columns:
            df = TimeSeriesFeatureEngineer.extract_time_of_day_features(df)

        # Filter to morning observations
        morning_df = df[df['hour'] < cutoff_hour].copy()

        # Calculate stats for each weather variable
        agg_dict = {}

        # Dewpoint (humidity indicator)
        if 'dwpf' in morning_df.columns:
            agg_dict['dwpf'] = ['mean', 'min', 'max']

        # Wind speed
        if 'sknt' in morning_df.columns:
            agg_dict['sknt'] = ['mean', 'max']

        # Relative humidity
        if 'relh' in morning_df.columns:
            agg_dict['relh'] = ['mean']

        # Precipitation
        if 'p01i' in morning_df.columns:
            agg_dict['p01i'] = ['sum']  # Total precip in morning

        if not agg_dict:
            # No weather variables available
            return morning_df.groupby(date_col).size().reset_index(name='_count').drop('_count', axis=1)

        weather_stats = morning_df.groupby(date_col).agg(agg_dict).reset_index()

        # Flatten column names
        new_cols = [date_col]
        for col in weather_stats.columns[1:]:
            if isinstance(col, tuple):
                var, stat = col
                new_cols.append(f'{var}_{stat}')
            else:
                new_cols.append(col)

        weather_stats.columns = new_cols

        # Ensure p01i_sum always exists (set to 0 if missing)
        if 'p01i_sum' not in weather_stats.columns:
            weather_stats['p01i_sum'] = 0.0

        return weather_stats

    @staticmethod
    def create_forecast_features(
        df: pd.DataFrame,
        forecast_high: Optional[pd.Series] = None
    ) -> pd.DataFrame:
        """
        Add forecast-based features.

        Args:
            df: DataFrame with date column
            forecast_high: Series with forecasted high temperatures (indexed by date)

        Returns:
            DataFrame with added forecast features
        """
        df = df.copy()

        if forecast_high is not None:
            df['forecast_high'] = df['date'].map(forecast_high)

            # Calculate difference from current max observed
            if 'temp_max_so_far' in df.columns:
                df['forecast_minus_observed'] = df['forecast_high'] - df['temp_max_so_far']

        return df

    @staticmethod
    def create_lagged_features(
        df: pd.DataFrame,
        daily_highs: pd.Series,
        lags: list = [1, 2, 3]
    ) -> pd.DataFrame:
        """
        Add lagged daily high temperatures.

        Args:
            df: DataFrame with date column
            daily_highs: Series with actual daily highs (indexed by date)
            lags: List of lag days to create features for

        Returns:
            DataFrame with added lag features
        """
        df = df.copy()

        # Convert daily_highs Series to dict for faster lookup
        # Ensure dates are normalized (date only, no time)
        daily_highs_dict = {}
        for date, value in daily_highs.items():
            if isinstance(date, str):
                date = pd.to_datetime(date).date()
            elif isinstance(date, pd.Timestamp):
                date = date.date()
            daily_highs_dict[date] = value

        for lag in lags:
            col_name = f'tmax_lag_{lag}d'
            df[col_name] = df['date'].apply(
                lambda d: daily_highs_dict.get(
                    (pd.to_datetime(d) - pd.Timedelta(days=lag)).date(),
                    np.nan
                )
            )

        return df

    @staticmethod
    def create_temporal_features(df: pd.DataFrame, date_col: str = 'date') -> pd.DataFrame:
        """
        Add temporal features (day of year, month, etc.).

        Args:
            df: DataFrame with date column
            date_col: Name of date column

        Returns:
            DataFrame with temporal features
        """
        df = df.copy()

        # Convert to datetime if needed
        if not pd.api.types.is_datetime64_any_dtype(df[date_col]):
            df[date_col] = pd.to_datetime(df[date_col])

        df['day_of_year'] = df[date_col].dt.dayofyear
        df['month'] = df[date_col].dt.month
        df['day_of_week'] = df[date_col].dt.dayofweek

        # Cyclical encoding
        df['day_of_year_sin'] = np.sin(2 * np.pi * df['day_of_year'] / 365)
        df['day_of_year_cos'] = np.cos(2 * np.pi * df['day_of_year'] / 365)

        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)

        return df

    def create_all_features(
        self,
        timeseries_df: pd.DataFrame,
        daily_df: Optional[pd.DataFrame] = None,
        forecast_df: Optional[pd.DataFrame] = None,
        cutoff_hour: int = 12
    ) -> pd.DataFrame:
        """
        Create complete feature set from time series data.

        Args:
            timeseries_df: DataFrame with intraday observations
                Required columns: 'valid' (timestamp), 'temp_f_cleaned'
            daily_df: DataFrame with daily highs (for lag features)
                Required columns: 'date', 'TMAX'
            forecast_df: DataFrame with forecasts
                Required columns: 'date', 'forecast_high'
            cutoff_hour: Hour of day to use for feature creation (default: 12)

        Returns:
            DataFrame with one row per day and all features
        """
        # Extract time features
        ts_df = self.extract_time_of_day_features(timeseries_df.copy())

        # Calculate intraday temperature stats
        daily_features = self.calculate_intraday_stats(
            ts_df,
            cutoff_hour=cutoff_hour
        )

        # Calculate weather variable stats (wind, dewpoint, etc.)
        weather_stats = self.calculate_weather_variable_stats(
            ts_df,
            cutoff_hour=cutoff_hour
        )

        # Merge weather stats with temperature features
        daily_features = daily_features.merge(weather_stats, on='date', how='left')

        # Add temporal features (this converts date to datetime64[ns])
        daily_features = self.create_temporal_features(daily_features)

        # Add forecast features if available
        if forecast_df is not None:
            # Handle both Series and DataFrame
            if isinstance(forecast_df, pd.DataFrame):
                # Ensure date column is in proper format
                if 'date' in forecast_df.columns:
                    forecast_df_copy = forecast_df.copy()
                    # Convert to datetime64[ns] to match daily_features after create_temporal_features
                    forecast_df_copy['date'] = pd.to_datetime(forecast_df_copy['date'])
                    # Ensure daily_features date is also datetime64[ns]
                    daily_features['date'] = pd.to_datetime(daily_features['date'])
                    daily_features = daily_features.merge(
                        forecast_df_copy,
                        on='date',
                        how='left'
                    )
                else:
                    forecast_series = forecast_df.set_index('date')['forecast_high']
                    daily_features = self.create_forecast_features(
                        daily_features,
                        forecast_high=forecast_series
                    )
            else:
                daily_features = self.create_forecast_features(
                    daily_features,
                    forecast_high=forecast_df
                )

        # Add lagged features if historical data available
        if daily_df is not None:
            daily_highs_series = daily_df.set_index('date')['TMAX']
            daily_features = self.create_lagged_features(
                daily_features,
                daily_highs=daily_highs_series
            )

        return daily_features


# Demonstration and testing
if __name__ == "__main__":
    print("Time Series Feature Engineering - Demonstration")
    print("=" * 70)

    # Create sample time series data (one day of observations)
    sample_date = pd.to_datetime('2025-11-26')
    timestamps = pd.date_range(
        start=sample_date + pd.Timedelta(hours=6),
        end=sample_date + pd.Timedelta(hours=14),
        freq='30min'
    )

    # Simulate temperature rising through the morning
    temps = [25 + i * 1.5 + np.random.normal(0, 0.5) for i in range(len(timestamps))]

    timeseries_data = pd.DataFrame({
        'valid': timestamps,
        'temp_f_cleaned': temps,
        'obs_type': ['5-minute'] * len(timestamps)
    })

    print("\n1. Sample Time Series Data (Morning Observations)")
    print("-" * 70)
    print(timeseries_data[['valid', 'temp_f_cleaned']].head(10))

    # Initialize feature engineer
    fe = TimeSeriesFeatureEngineer()

    # Extract time features
    print("\n2. Time-of-Day Features")
    print("-" * 70)
    ts_with_time = fe.extract_time_of_day_features(timeseries_data)
    print(ts_with_time[['valid', 'hour', 'hour_sin', 'is_morning']].head())

    # Calculate intraday stats
    print("\n3. Intraday Statistics (up to 12:00)")
    print("-" * 70)
    daily_stats = fe.calculate_intraday_stats(ts_with_time, cutoff_hour=12)
    print(daily_stats[[
        'date', 'temp_max_so_far', 'temp_min_morning',
        'temp_mean_morning', 'temp_trend', 'num_obs_morning'
    ]])

    # Create sample daily highs for lag features
    historical_highs = pd.DataFrame({
        'date': pd.date_range(end=sample_date - pd.Timedelta(days=1), periods=7),
        'TMAX': [30, 32, 35, 28, 26, 31, 33]
    })

    # Create sample forecast
    forecast_data = pd.DataFrame({
        'date': [sample_date],
        'forecast_high': [40.0]
    })

    # Create all features
    print("\n4. Complete Feature Set")
    print("-" * 70)
    all_features = fe.create_all_features(
        timeseries_df=timeseries_data,
        daily_df=historical_highs,
        forecast_df=forecast_data,
        cutoff_hour=12
    )

    print("\nFeature columns created:")
    print(all_features.columns.tolist())

    print("\nFeature values:")
    print(all_features.T)

    print("\n" + "=" * 70)
    print("✓ Feature engineering demonstration complete!")
    print("\nKey features for prediction:")
    print("1. temp_max_so_far - Highest temp observed up to noon")
    print("2. temp_trend - Rate of temperature increase (°F/hour)")
    print("3. forecast_high - Professional forecast for the day")
    print("4. tmax_lag_1d - Yesterday's actual high")
    print("5. day_of_year_sin/cos - Seasonal patterns")
