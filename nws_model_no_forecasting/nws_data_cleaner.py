"""
NWS Data Cleaning Module
Handles Fahrenheit <-> Celsius conversion errors as described in the Kalshi Reddit post

Key insights from the Reddit post:
1. Hourly stations: temp rounded to 0.1°F → 0.1°C → back to °F (minor error)
2. 5-minute stations: temp rounded to whole °F → whole °C → back to °F (significant error)
3. Daily high: Max across ALL observations, rounded to whole °F (no C conversion)

For 5-minute stations, most Celsius values could come from TWO different Fahrenheit values.
We need to reverse-engineer the possible original temps from the reported Celsius.
"""
import pandas as pd
import numpy as np
from typing import Tuple, List


class NWSDataCleaner:
    """
    Cleans NWS temperature data by reverse-engineering F->C->F conversion errors.
    """

    @staticmethod
    def fahrenheit_to_celsius_whole(temp_f: float) -> int:
        """
        Convert Fahrenheit to Celsius using NWS 5-minute station logic.

        Process:
        1. Round to whole °F
        2. Convert to °C
        3. Round to whole °C

        Args:
            temp_f: Temperature in Fahrenheit

        Returns:
            Celsius value as integer (what NWS reports)
        """
        temp_f_rounded = round(temp_f)
        temp_c = (temp_f_rounded - 32) * 5 / 9
        temp_c_rounded = round(temp_c)
        return temp_c_rounded

    @staticmethod
    def celsius_to_fahrenheit_reverse(temp_c: int) -> Tuple[float, float]:
        """
        Reverse-engineer possible original Fahrenheit values from reported Celsius.

        For 5-minute stations:
        - NWS reports whole °C
        - This C value could have come from a range of °F values
        - We calculate the min and max possible °F values

        Args:
            temp_c: Reported Celsius temperature (integer)

        Returns:
            (min_possible_f, max_possible_f): Range of possible original temps

        Example:
            If NWS reports 0°C, the original temp could have been:
            - As low as 31.5°F (rounds to 32°F → 0°C)
            - As high as 32.4°F (rounds to 32°F → 0°C)
        """
        # The reported C value came from rounding a range:
        # temp_c - 0.5 <= actual_c < temp_c + 0.5
        min_c = temp_c - 0.5
        max_c = temp_c + 0.5

        # Convert back to Fahrenheit
        min_f = min_c * 9 / 5 + 32
        max_f = max_c * 9 / 5 + 32

        return (min_f, max_f)

    @staticmethod
    def get_possible_fahrenheit_values(temp_c: int) -> List[int]:
        """
        Get list of whole Fahrenheit values that could round to this Celsius value.

        For 5-minute stations, we need to find all whole °F values that:
        1. Round to a °F value
        2. Convert to °C
        3. Round to the reported °C value

        Args:
            temp_c: Reported Celsius temperature (integer)

        Returns:
            List of possible whole Fahrenheit values

        Example:
            If NWS reports 0°C, possible original whole °F values:
            - 32°F (rounds to 32°F → 0°C → rounds to 0°C) ✓
            - 31°F (rounds to 31°F → -0.56°C → rounds to -1°C) ✗
            - 33°F (rounds to 33°F → 0.56°C → rounds to 1°C) ✗

            Usually there are 1-2 possible values.
        """
        # Get range of possible °F values
        min_f, max_f = NWSDataCleaner.celsius_to_fahrenheit_reverse(temp_c)

        # Test all whole °F values in the expanded range
        possible_values = []
        for test_f in range(int(min_f) - 1, int(max_f) + 2):
            # See if this °F value would round to the reported °C
            if NWSDataCleaner.fahrenheit_to_celsius_whole(test_f) == temp_c:
                possible_values.append(test_f)

        return possible_values

    @staticmethod
    def clean_5minute_temperatures(df: pd.DataFrame, temp_c_col: str = 'temp_c') -> pd.DataFrame:
        """
        Clean 5-minute station temperatures by reverse-engineering possible °F values.

        Adds columns:
        - temp_f_min: Minimum possible °F value
        - temp_f_max: Maximum possible °F value
        - temp_f_estimated: Best estimate (midpoint)
        - temp_f_uncertainty: Uncertainty range (max - min)
        - possible_f_values: List of possible whole °F values

        Args:
            df: DataFrame with 'temp_c' column (reported Celsius)
            temp_c_col: Name of Celsius temperature column

        Returns:
            DataFrame with added columns
        """
        df = df.copy()

        # Get possible Fahrenheit values for each Celsius reading
        df['possible_f_values'] = df[temp_c_col].apply(
            lambda c: NWSDataCleaner.get_possible_fahrenheit_values(int(c)) if pd.notna(c) else []
        )

        # Calculate min, max, and estimated values
        df['temp_f_min'] = df['possible_f_values'].apply(
            lambda vals: min(vals) if vals else np.nan
        )
        df['temp_f_max'] = df['possible_f_values'].apply(
            lambda vals: max(vals) if vals else np.nan
        )
        df['temp_f_estimated'] = (df['temp_f_min'] + df['temp_f_max']) / 2
        df['temp_f_uncertainty'] = df['temp_f_max'] - df['temp_f_min']

        return df

    @staticmethod
    def identify_kalshi_range_conflicts(df: pd.DataFrame) -> pd.DataFrame:
        """
        Identify observations where possible °F values span multiple Kalshi ranges.

        Kalshi temperature markets are typically in 2-degree ranges:
        - 30-32°F
        - 32-34°F
        - 34-36°F
        etc.

        If temp_f_min and temp_f_max span different ranges, prediction is ambiguous.

        Args:
            df: DataFrame with 'temp_f_min' and 'temp_f_max' columns

        Returns:
            DataFrame with added 'kalshi_range_conflict' boolean column
        """
        df = df.copy()

        # Calculate which Kalshi range each value falls into
        # Kalshi ranges are typically 2°F wide
        df['kalshi_range_min'] = (df['temp_f_min'] // 2) * 2
        df['kalshi_range_max'] = (df['temp_f_max'] // 2) * 2

        # Flag conflicts where min and max are in different ranges
        df['kalshi_range_conflict'] = df['kalshi_range_min'] != df['kalshi_range_max']

        return df

    @staticmethod
    def clean_hourly_temperatures(df: pd.DataFrame, temp_c_col: str = 'temp_c') -> pd.DataFrame:
        """
        Clean hourly station temperatures (minimal conversion error).

        Hourly stations:
        - Record to 0.1°F precision
        - Convert to 0.1°C
        - Convert back to °F

        The error is typically very small (<< 1°F).

        Args:
            df: DataFrame with Celsius temperature column
            temp_c_col: Name of Celsius temperature column

        Returns:
            DataFrame with 'temp_f_converted' column
        """
        df = df.copy()

        # Simple C to F conversion (reported C is already rounded to 0.1)
        df['temp_f_converted'] = df[temp_c_col] * 9 / 5 + 32

        # The error introduced is minimal
        df['temp_f_error_estimate'] = 0.2  # Typically < 0.2°F

        return df

    @staticmethod
    def combine_station_types(
        df: pd.DataFrame,
        obs_type_col: str = 'obs_type',
        temp_c_col: str = 'temp_c'
    ) -> pd.DataFrame:
        """
        Clean temperatures based on observation type (hourly vs 5-minute).

        Args:
            df: DataFrame with 'obs_type' and temperature columns
            obs_type_col: Name of observation type column ('hourly' or '5-minute')
            temp_c_col: Name of Celsius temperature column

        Returns:
            DataFrame with cleaned temperature column 'temp_f_cleaned'
        """
        df = df.copy()

        # Initialize new columns
        df['temp_f_cleaned'] = np.nan
        df['temp_f_uncertainty'] = 0.0

        # Clean 5-minute observations
        mask_5min = df[obs_type_col] == '5-minute'
        if mask_5min.any():
            df_5min_cleaned = NWSDataCleaner.clean_5minute_temperatures(
                df[mask_5min].copy(),
                temp_c_col=temp_c_col
            )
            # Update only the cleaned columns
            for col in ['temp_f_min', 'temp_f_max', 'temp_f_estimated', 'temp_f_uncertainty', 'possible_f_values']:
                if col in df_5min_cleaned.columns:
                    df.loc[mask_5min, col] = df_5min_cleaned[col].values
            df.loc[mask_5min, 'temp_f_cleaned'] = df_5min_cleaned['temp_f_estimated'].values

        # Clean hourly observations
        mask_hourly = df[obs_type_col] == 'hourly'
        if mask_hourly.any():
            df_hourly_cleaned = NWSDataCleaner.clean_hourly_temperatures(
                df[mask_hourly].copy(),
                temp_c_col=temp_c_col
            )
            # Update only the cleaned columns
            for col in ['temp_f_converted', 'temp_f_error_estimate']:
                if col in df_hourly_cleaned.columns:
                    df.loc[mask_hourly, col] = df_hourly_cleaned[col].values
            df.loc[mask_hourly, 'temp_f_cleaned'] = df_hourly_cleaned['temp_f_converted'].values
            df.loc[mask_hourly, 'temp_f_uncertainty'] = df_hourly_cleaned['temp_f_error_estimate'].values

        return df


# Demonstration and testing
if __name__ == "__main__":
    print("NWS Temperature Data Cleaning - Demonstration")
    print("=" * 70)

    # Example 1: Reverse-engineering 5-minute station temperatures
    print("\n1. Reverse-Engineering 5-Minute Station Temperatures")
    print("-" * 70)

    test_celsius_values = [0, 1, -1, 10, 20, 32]

    for temp_c in test_celsius_values:
        possible_f = NWSDataCleaner.get_possible_fahrenheit_values(temp_c)
        min_f, max_f = NWSDataCleaner.celsius_to_fahrenheit_reverse(temp_c)

        print(f"\nReported: {temp_c}°C")
        print(f"  Possible whole °F values: {possible_f}")
        print(f"  Range: {min_f:.1f}°F to {max_f:.1f}°F")

        # Check if this spans multiple Kalshi ranges
        kalshi_min = (min(possible_f) // 2) * 2
        kalshi_max = (max(possible_f) // 2) * 2
        if kalshi_min != kalshi_max:
            print(f"  ⚠ CONFLICT: Spans Kalshi ranges {kalshi_min}-{kalshi_min+2}°F and {kalshi_max}-{kalshi_max+2}°F")
        else:
            print(f"  ✓ Clear: Falls in Kalshi range {kalshi_min}-{kalshi_min+2}°F")

    # Example 2: Cleaning a sample dataset
    print("\n\n2. Sample Data Cleaning")
    print("-" * 70)

    # Create sample data
    sample_data = pd.DataFrame({
        'timestamp': pd.date_range('2025-11-26 08:00', periods=6, freq='5min'),
        'obs_type': ['hourly', '5-minute', '5-minute', '5-minute', '5-minute', 'hourly'],
        'temp_c': [0, 0, 1, 2, 3, 10.0]  # Reported Celsius values
    })

    print("\nOriginal data:")
    print(sample_data)

    # Clean the data
    cleaned_data = NWSDataCleaner.combine_station_types(sample_data)

    print("\nCleaned data:")
    print(cleaned_data[[
        'timestamp', 'obs_type', 'temp_c',
        'temp_f_cleaned', 'temp_f_uncertainty'
    ]])

    # Example 3: Identifying Kalshi range conflicts
    print("\n\n3. Kalshi Range Conflict Detection")
    print("-" * 70)

    if 'temp_f_min' in cleaned_data.columns:
        cleaned_data = NWSDataCleaner.identify_kalshi_range_conflicts(cleaned_data)

        print("\nObservations with Kalshi range conflicts:")
        conflicts = cleaned_data[cleaned_data['kalshi_range_conflict'] == True]
        if not conflicts.empty:
            print(conflicts[[
                'timestamp', 'temp_c', 'temp_f_min', 'temp_f_max',
                'kalshi_range_min', 'kalshi_range_max'
            ]])
        else:
            print("No conflicts found in this sample")

    print("\n" + "=" * 70)
    print("✓ Cleaning demonstration complete!")
    print("\nNext steps:")
    print("1. Collect historical KDEN time series data (IEM API)")
    print("2. Apply this cleaning to all observations")
    print("3. Calculate daily highs from cleaned data")
    print("4. Compare to official NOAA daily highs for validation")
