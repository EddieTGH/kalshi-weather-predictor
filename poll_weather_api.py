import requests
import time
import os
from datetime import datetime, timedelta
from forecast_fetcher import ForecastManager

# Try to import storage handler for cloud storage support
try:
    from storage_handler import get_storage_handler
    STORAGE_AVAILABLE = True
except ImportError:
    STORAGE_AVAILABLE = False
    print("⚠ storage_handler not available, using local file only")

# Configuration
STATION = os.getenv('STATION', 'KDEN')
BASE_URL = "https://api.weather.gov/stations/{}/observations/{}"
OUTPUT_FILE = "observation_times.txt"

# Starting observation time (UTC) - can be overridden by environment variable
default_start = "2025-11-26T15:35:00"
start_time_str = os.getenv('STARTING_TIME_UTC', default_start)
try:
    STARTING_TIME = datetime.fromisoformat(start_time_str)
except ValueError:
    print(f"⚠ Invalid STARTING_TIME_UTC format, using default: {default_start}")
    STARTING_TIME = datetime.fromisoformat(default_start)

def utc_to_mst(utc_dt):
    """Convert UTC datetime to MST (UTC-7)"""
    mst_dt = utc_dt - timedelta(hours=7)
    return mst_dt

def format_time_hhmmss(dt):
    """Format datetime as HH:MM:SS"""
    return dt.strftime("%H:%M:%S")

def format_time_hhmm(dt):
    """Format datetime as HH:MM"""
    return dt.strftime("%H:%M")

def celsius_to_fahrenheit(celsius):
    """Convert Celsius to Fahrenheit"""
    if celsius is None:
        return None
    return (celsius * 9/5) + 32

def try_observation(observation_time_utc):
    """
    Try to fetch a specific observation endpoint.
    Returns (found_time, temp_fahrenheit, observation_time_utc) if found, or None if 404.
    """
    observation_time_str = observation_time_utc.strftime("%Y-%m-%dT%H:%M:%S+00:00")
    endpoint = BASE_URL.format(STATION, observation_time_str)

    try:
        response = requests.get(endpoint)

        if response.status_code != 404:
            data = response.json()
            # Check if it's not the error response
            if "correlationId" not in data or data.get("status") != 404:
                # Extract temperature
                temp_celsius = None
                temp_fahrenheit = None
                try:
                    temp_celsius = data.get("properties", {}).get("temperature", {}).get("value")
                    if temp_celsius is not None:
                        temp_fahrenheit = celsius_to_fahrenheit(temp_celsius)
                except Exception as e:
                    print(f"Warning: Could not extract temperature: {e}")

                return datetime.utcnow(), temp_fahrenheit, observation_time_utc
    except Exception as e:
        print(f"Error checking {observation_time_str}: {e}")

    return None

def check_observation(observation_time_utc):
    """
    Poll a specific observation endpoint until it becomes available.
    If waiting more than 15 minutes, try 5-minute intervals for the next minute.
    Returns the timestamp when it was found, temperature, and actual observation time found.
    """
    # Convert to MST for display
    observation_time_mst = utc_to_mst(observation_time_utc)

    print(f"\n{'='*80}")
    print(f"Now polling for: {format_time_hhmm(observation_time_mst)} MST observation")
    print(f"{'='*80}")

    start_polling_time = datetime.now()

    while True:
        current_time = datetime.now()
        elapsed_minutes = (current_time - start_polling_time).total_seconds() / 60

        # Try the main observation time
        result = try_observation(observation_time_utc)
        if result:
            found_time, temp_fahrenheit, found_obs_time = result
            found_obs_time_mst = utc_to_mst(found_obs_time)
            found_time_mst = utc_to_mst(found_time)
            print(f"\n{'='*80}")
            print(f"✓ FOUND {format_time_hhmm(found_obs_time_mst)} Observation AT {format_time_hhmmss(found_time_mst)}")
            if temp_fahrenheit is not None:
                print(f"✓ Temperature: {temp_fahrenheit:.1f}°F")
            print(f"{'='*80}\n")
            return found_time, temp_fahrenheit, found_obs_time

        print(f"[{format_time_hhmmss(current_time)}] Still 404 (Not Found) - Elapsed: {elapsed_minutes:.1f} min")

        # If we've been waiting more than 15 minutes, try 5-minute intervals
        if elapsed_minutes >= 15:
            print(f"\n{'*'*80}")
            print(f"⚠ 15+ minutes elapsed. Trying 5-minute intervals for next hour...")
            print(f"{'*'*80}")

            # Try observations at 5-minute intervals for the two hours
            for minutes_offset in range(5, 61, 5):
                check_time = observation_time_utc + timedelta(minutes=minutes_offset)
                check_time_mst = utc_to_mst(check_time)

                print(f"Trying {check_time_mst.strftime('%H:%M:%S')}...", end=" ")
                result = try_observation(check_time)

                if result:
                    found_time, temp_fahrenheit, found_obs_time = result
                    found_obs_time_mst = utc_to_mst(found_obs_time)
                    found_time_mst = utc_to_mst(found_time)
                    print(f"✓ FOUND!")
                    print(f"\n{'='*80}")
                    print(f"✓ FOUND {found_obs_time_mst.strftime('%H:%M:%S')} Observation AT {format_time_hhmmss(found_time_mst)}")
                    if temp_fahrenheit is not None:
                        print(f"✓ Temperature: {temp_fahrenheit:.1f}°F")
                    print(f"{'='*80}\n")
                    return found_time, temp_fahrenheit, found_obs_time
                else:
                    print("404")

            print("\nNo observations found in 5-minute intervals. Skipping to next 5-minute interval.")
            return None, None, None

        # Wait 5 seconds before next check
        time.sleep(5)

def main():
    """Main loop to continuously check observations."""
    print("Starting continuous observation polling...")
    print(f"Station: {STATION}")
    print(f"Starting from: {STARTING_TIME.strftime('%Y-%m-%d %H:%M:%S')} UTC")

    # Initialize storage handler
    if STORAGE_AVAILABLE:
        storage = get_storage_handler()
    else:
        # Fallback to None, will use direct file writing
        storage = None
        print(f"Results will be saved to: {OUTPUT_FILE}")

    # Initialize forecast manager and fetch initial forecast
    forecast_manager = ForecastManager()
    forecast_manager.fetch_forecast()
    forecast_manager.print_forecast_summary()

    current_observation_time = STARTING_TIME

    # Main polling loop
    while True:
        # Check for this observation
        found_time, temp_fahrenheit, found_obs_time = check_observation(current_observation_time)

        # If nothing was found (skipped due to 20-min timeout), move to next interval
        if found_time is None:
            print(f"⚠ Skipping - no observation found. Moving to next 5-minute interval.")
            current_observation_time += timedelta(minutes=5)
            continue

        # Convert observation time to MST (use the actual found observation time)
        observation_time_mst = utc_to_mst(found_obs_time)
        found_time_mst = utc_to_mst(found_time)

        # Calculate delay in minutes
        delay_minutes = (found_time_mst - observation_time_mst).total_seconds() / 60

        # Get forecast and calculate delta
        forecast_temp = forecast_manager.get_forecast(observation_time_mst)

        # Build log entry with forecast comparison
        if temp_fahrenheit is not None:
            if forecast_temp is not None:
                delta = temp_fahrenheit - forecast_temp
                log_entry = f"✓ FOUND {observation_time_mst.strftime('%H:%M:%S')} Observation AT {format_time_hhmmss(found_time_mst)} | Delay: {delay_minutes:.0f} min | Temp: {temp_fahrenheit:.1f}°F | Forecasted: {forecast_temp:.1f}°F | Diff: {delta:+.1f}°F"
            else:
                log_entry = f"✓ FOUND {observation_time_mst.strftime('%H:%M:%S')} Observation AT {format_time_hhmmss(found_time_mst)} | Delay: {delay_minutes:.0f} min | Temp: {temp_fahrenheit:.1f}°F | Forecasted: N/A | Diff: N/A"
        else:
            log_entry = f"✓ FOUND {observation_time_mst.strftime('%H:%M:%S')} Observation AT {format_time_hhmmss(found_time_mst)} | Delay: {delay_minutes:.0f} min | Temp: N/A | Forecasted: N/A | Diff: N/A"

        # Write to storage (S3 or local file)
        if storage:
            storage.append(log_entry)
        else:
            # Fallback to direct file writing
            with open(OUTPUT_FILE, 'a') as f:
                f.write(log_entry + "\n")

        print(f"Logged: {log_entry}")

        # Check if we just finished :50, if so, check :53 before moving to :55
        current_minute = current_observation_time.minute
        if current_minute == 50:
            print("\n" + "~"*80)
            print("Checking :53 observation (special hourly observation)")
            print("~"*80)

            # Create :53 observation time
            observation_53 = current_observation_time.replace(minute=53)

            # Check for :53 observation
            found_time_53, temp_fahrenheit_53, found_obs_time_53 = check_observation(observation_53)

            if found_time_53 is not None:
                # Log the :53 observation
                observation_time_mst_53 = utc_to_mst(found_obs_time_53)
                found_time_mst_53 = utc_to_mst(found_time_53)
                delay_minutes_53 = (found_time_mst_53 - observation_time_mst_53).total_seconds() / 60

                # Get forecast and calculate delta for :53
                forecast_temp_53 = forecast_manager.get_forecast(observation_time_mst_53)

                # Build log entry with forecast comparison
                if temp_fahrenheit_53 is not None:
                    if forecast_temp_53 is not None:
                        delta_53 = temp_fahrenheit_53 - forecast_temp_53
                        log_entry_53 = f"✓ FOUND {observation_time_mst_53.strftime('%H:%M:%S')} Observation AT {format_time_hhmmss(found_time_mst_53)} | Delay: {delay_minutes_53:.0f} min | Temp: {temp_fahrenheit_53:.1f}°F | Forecasted: {forecast_temp_53:.1f}°F | Diff: {delta_53:+.1f}°F"
                    else:
                        log_entry_53 = f"✓ FOUND {observation_time_mst_53.strftime('%H:%M:%S')} Observation AT {format_time_hhmmss(found_time_mst_53)} | Delay: {delay_minutes_53:.0f} min | Temp: {temp_fahrenheit_53:.1f}°F | Forecasted: N/A | Diff: N/A"
                else:
                    log_entry_53 = f"✓ FOUND {observation_time_mst_53.strftime('%H:%M:%S')} Observation AT {format_time_hhmmss(found_time_mst_53)} | Delay: {delay_minutes_53:.0f} min | Temp: N/A | Forecasted: N/A | Diff: N/A"

                # Write to storage (S3 or local file)
                if storage:
                    storage.append(log_entry_53)
                else:
                    with open(OUTPUT_FILE, 'a') as f:
                        f.write(log_entry_53 + "\n")

                print(f"Logged: {log_entry_53}")
            else:
                print(f"⚠ Skipping :53 - no observation found.")

        # Increment by 5 minutes for next observation
        current_observation_time += timedelta(minutes=5)

        print(f"\nMoving to next observation: {current_observation_time.strftime('%Y-%m-%d %H:%M:%S')} UTC")

if __name__ == "__main__":
    main()
