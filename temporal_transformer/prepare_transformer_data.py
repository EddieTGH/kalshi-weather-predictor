"""
Prepare Sequence Data for Temporal Transformer

Converts time series observations into sequences for transformer training.

Example:
    For predicting the daily high on Nov 26:
    - Input sequence: Observations from 6 AM to 12 PM (12 hourly observations)
    - Features per observation: temp, wind, humidity, dewpoint, etc.
    - Output: Daily high temperature

This creates (sequence_length, n_features) arrays from the raw time series.
"""
import pandas as pd
import numpy as np
from datetime import time as datetime_time
from typing import Tuple, List, Optional


class TransformerDataPrep:
    """
    Prepares time series data for transformer models.
    """

    def __init__(
        self,
        sequence_hours=12,
        start_hour=0,
        feature_columns=None,
        include_forecast=True
    ):
        """
        Initialize data preparation.

        Args:
            sequence_hours: Number of hours to include in each sequence
            start_hour: Starting hour of the day (0 = midnight)
            feature_columns: List of feature columns to use
            include_forecast: If True, add hourly forecast temps as a feature
        """
        self.sequence_hours = sequence_hours
        self.start_hour = start_hour
        self.include_forecast = include_forecast

        # Base features
        base_features = [
            'tmpf', 'dwpf', 'sknt', 'relh', 'p01i',
            'hour_sin', 'hour_cos'
        ]

        # Add forecast if requested (daily high/low as static features)
        if include_forecast:
            base_features.extend(['forecast_high', 'forecast_low'])

        self.feature_columns = feature_columns or base_features

    def create_sequences(
        self,
        timeseries_df: pd.DataFrame,
        daily_df: pd.DataFrame,
        daily_forecast_df: Optional[pd.DataFrame] = None,
        allow_nan: bool = False
    ) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        """
        Create sequences from time series data.

        Args:
            timeseries_df: DataFrame with time series observations
                Required columns: 'valid' (timestamp), feature columns
            daily_df: DataFrame with daily highs
                Required columns: 'date', 'TMAX'
            daily_forecast_df: Optional DataFrame with daily forecasts
                Required columns: 'date', 'forecast_high', 'forecast_low' (or ensemble means)
            allow_nan: If True, keep sequences with NaN values (for prediction mode)
                      If False, filter out NaN sequences (for training mode)

        Returns:
            X: Sequences array (n_samples, seq_len, n_features)
            y: Targets array (n_samples,)
            metadata: DataFrame with date and other info for each sample
        """
        print("\n" + "=" * 80)
        print("CREATING TRANSFORMER SEQUENCES")
        print("=" * 80)

        # Ensure proper date/time columns
        timeseries_df = timeseries_df.copy()
        timeseries_df['valid'] = pd.to_datetime(timeseries_df['valid'])
        timeseries_df['date'] = timeseries_df['valid'].dt.date
        timeseries_df['hour'] = timeseries_df['valid'].dt.hour
        timeseries_df['minute'] = timeseries_df['valid'].dt.minute

        # Add time-of-day features if not present
        if 'hour_sin' not in timeseries_df.columns:
            timeseries_df['hour_sin'] = np.sin(2 * np.pi * timeseries_df['hour'] / 24)
            timeseries_df['hour_cos'] = np.cos(2 * np.pi * timeseries_df['hour'] / 24)

        # Merge daily forecast data if provided
        if self.include_forecast and daily_forecast_df is not None:
            print(f"\n  Merging daily forecast data...")
            daily_forecast_df = daily_forecast_df.copy()

            # Ensure date columns are properly formatted
            if 'date' in daily_forecast_df.columns:
                daily_forecast_df['date'] = pd.to_datetime(daily_forecast_df['date']).dt.date

            # Select forecast columns (try ensemble first, fallback to individual models)
            forecast_cols = []
            if 'forecast_ensemble_high_mean' in daily_forecast_df.columns:
                forecast_cols = ['date', 'forecast_ensemble_high_mean', 'forecast_ensemble_low_mean']
                rename_dict = {
                    'forecast_ensemble_high_mean': 'forecast_high',
                    'forecast_ensemble_low_mean': 'forecast_low'
                }
            elif 'forecast_high' in daily_forecast_df.columns:
                forecast_cols = ['date', 'forecast_high', 'forecast_low']
                rename_dict = {}
            else:
                # Use first available model's forecast
                high_cols = [c for c in daily_forecast_df.columns if '_high' in c]
                low_cols = [c for c in daily_forecast_df.columns if '_low' in c]
                if high_cols and low_cols:
                    forecast_cols = ['date', high_cols[0], low_cols[0]]
                    rename_dict = {high_cols[0]: 'forecast_high', low_cols[0]: 'forecast_low'}
                    print(f"  Using {high_cols[0]} and {low_cols[0]} for forecasts")

            if forecast_cols:
                forecast_subset = daily_forecast_df[forecast_cols].copy()
                if rename_dict:
                    forecast_subset = forecast_subset.rename(columns=rename_dict)

                # Merge on date (broadcasts daily forecast to all observations that day)
                timeseries_df = timeseries_df.merge(
                    forecast_subset,
                    on='date',
                    how='left'
                )

                # Fill missing values
                timeseries_df['forecast_high'] = timeseries_df['forecast_high'].fillna(method='ffill').fillna(method='bfill')
                timeseries_df['forecast_low'] = timeseries_df['forecast_low'].fillna(method='ffill').fillna(method='bfill')

                print(f"  ✓ Added forecast_high and forecast_low features")
            else:
                print(f"  ⚠ Warning: No suitable forecast columns found in daily_forecast_df")
                timeseries_df['forecast_high'] = np.nan
                timeseries_df['forecast_low'] = np.nan

        elif self.include_forecast:
            print(f"\n  ⚠ Warning: include_forecast=True but no daily_forecast_df provided")
            print(f"     Filling forecast features with NaN")
            timeseries_df['forecast_high'] = np.nan
            timeseries_df['forecast_low'] = np.nan

        # Prepare daily targets
        daily_df = daily_df.copy()
        daily_df['date'] = pd.to_datetime(daily_df['date']).dt.date

        # Get unique dates in time series
        dates = sorted(timeseries_df['date'].unique())

        print(f"\nConfiguration:")
        print(f"  Sequence length: {self.sequence_hours} hours")
        print(f"  Start hour: {self.start_hour}:00")
        print(f"  End hour: {self.start_hour + self.sequence_hours}:00")
        print(f"  Features: {len(self.feature_columns)}")
        for feat in self.feature_columns:
            print(f"    - {feat}")

        # Check which features are available
        available_features = [f for f in self.feature_columns if f in timeseries_df.columns]
        missing_features = [f for f in self.feature_columns if f not in timeseries_df.columns]

        if missing_features:
            print(f"\n⚠ Warning: Missing features: {missing_features}")
            print(f"  Using {len(available_features)} available features")
            self.feature_columns = available_features

        sequences = []
        targets = []
        metadata = []

        print(f"\nProcessing {len(dates)} days...")

        for date in dates:
            # Get observations for this date
            day_obs = timeseries_df[timeseries_df['date'] == date].copy()

            # Filter to desired time range
            day_obs = day_obs[
                (day_obs['hour'] >= self.start_hour) &
                (day_obs['hour'] < self.start_hour + self.sequence_hours)
            ].sort_values('valid')

            # Check if we have enough observations
            if len(day_obs) < self.sequence_hours * 0.5:  # At least 50% coverage
                continue

            # Get target (daily high) - optional for prediction mode
            daily_row = daily_df[daily_df['date'] == date]
            target = None

            # Check if TMAX column exists (training mode)
            if 'TMAX' in daily_df.columns:
                if daily_row.empty or pd.isna(daily_row['TMAX'].iloc[0]):
                    continue
                target = daily_row['TMAX'].iloc[0]
            else:
                # Prediction mode - no target needed
                if daily_row.empty:
                    continue
                target = np.nan  # Placeholder for prediction

            # Create sequence by sampling observations
            sequence = self._create_sequence_from_obs(day_obs, self.sequence_hours)

            if sequence is not None:
                sequences.append(sequence)
                targets.append(target)
                metadata.append({
                    'date': date,
                    'num_obs': len(day_obs),
                    'target': target
                })

        print(f"\n✓ Created {len(sequences)} sequences")

        if len(sequences) == 0:
            raise ValueError("No valid sequences created! Check your data.")

        X = np.array(sequences)
        y = np.array(targets)
        metadata_df = pd.DataFrame(metadata)

        print(f"\nOutput shapes:")
        print(f"  X: {X.shape} (n_samples, seq_len, n_features)")
        print(f"  y: {y.shape} (n_samples,)")

        # Check for NaN values
        nan_sequences = np.isnan(X).any(axis=(1, 2)).sum()
        if nan_sequences > 0:
            print(f"\n⚠ Warning: {nan_sequences} sequences contain NaN values")

            if allow_nan:
                print("  Keeping sequences with NaN (prediction mode)")
                print("  NaN values will be handled by the model")
            else:
                print("  These will be removed before training")

                # Remove sequences with NaN
                valid_mask = ~np.isnan(X).any(axis=(1, 2))
                X = X[valid_mask]
                y = y[valid_mask]
                metadata_df = metadata_df[valid_mask].reset_index(drop=True)

                print(f"  After removal: {X.shape[0]} sequences")

        print("\n" + "=" * 80)

        return X, y, metadata_df

    def _create_sequence_from_obs(
        self,
        observations: pd.DataFrame,
        target_length: int
    ) -> np.ndarray:
        """
        Create a fixed-length sequence from observations.

        If we have fewer observations than target_length, we interpolate.
        If we have more, we sample uniformly.

        Args:
            observations: DataFrame with observations for one day
            target_length: Desired sequence length

        Returns:
            Sequence array (target_length, n_features) or None if not enough data
        """
        if len(observations) == 0:
            return None

        # Extract feature values
        feature_matrix = observations[self.feature_columns].values

        # Handle NaN values by forward/backward fill
        for i in range(feature_matrix.shape[1]):
            col = feature_matrix[:, i]
            if np.isnan(col).any():
                # Forward fill
                mask = np.isnan(col)
                idx = np.where(~mask)[0]
                if len(idx) > 0:
                    col[mask] = np.interp(np.flatnonzero(mask), idx, col[idx])
                feature_matrix[:, i] = col

        # If we have exactly the right length, return as-is
        if len(feature_matrix) == target_length:
            return feature_matrix

        # If we have fewer observations, interpolate to target length
        elif len(feature_matrix) < target_length:
            # Create indices for interpolation
            old_indices = np.linspace(0, 1, len(feature_matrix))
            new_indices = np.linspace(0, 1, target_length)

            interpolated = np.zeros((target_length, feature_matrix.shape[1]))
            for i in range(feature_matrix.shape[1]):
                interpolated[:, i] = np.interp(new_indices, old_indices, feature_matrix[:, i])

            return interpolated

        # If we have more observations, sample uniformly
        else:
            indices = np.linspace(0, len(feature_matrix) - 1, target_length, dtype=int)
            return feature_matrix[indices]


# Example usage
if __name__ == "__main__":
    print("Transformer Data Preparation - Demo")
    print("=" * 80)

    # This would normally use real data
    # For demo, we'll just show the usage pattern

    print("\nUsage:")
    print("""
    # Load your data
    df_ts = pd.read_csv('data/kden_timeseries_3yr.csv')
    df_daily = pd.read_csv('data/raw_weather_data.csv')

    # Create data prep
    prep = TransformerDataPrep(
        sequence_hours=12,  # Use 12 hours of observations
        start_hour=0,       # Start at midnight
        feature_columns=['tmpf', 'dwpf', 'sknt', 'relh', 'p01i']
    )

    # Create sequences
    X, y, metadata = prep.create_sequences(df_ts, df_daily)

    # X is now ready for transformer training!
    # Shape: (n_samples, 12, n_features)
    """)

    print("\n" + "=" * 80)
    print("Ready to prepare real data!")
