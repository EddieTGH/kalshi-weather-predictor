import requests
import time
from datetime import datetime, timedelta

# Configuration
STATION = "KDEN"
BASE_URL = "https://api.weather.gov/stations/{}/observations/{}"
OUTPUT_FILE = "observation_times.txt"

# Starting observation time (UTC)
STARTING_TIME = datetime(2025, 11, 26, 5, 15, 0)

def utc_to_est(utc_dt):
    """Convert UTC datetime to EST (UTC-5)"""
    est_dt = utc_dt - timedelta(hours=5)
    return est_dt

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

                return datetime.now(), temp_fahrenheit, observation_time_utc
    except Exception as e:
        print(f"Error checking {observation_time_str}: {e}")

    return None

def check_observation(observation_time_utc):
    """
    Poll a specific observation endpoint until it becomes available.
    If waiting more than 20 minutes, try 5-second intervals for the next minute.
    Returns the timestamp when it was found, temperature, and actual observation time found.
    """
    # Convert to EST for display
    observation_time_est = utc_to_est(observation_time_utc)

    print(f"\n{'='*80}")
    print(f"Now polling for: {format_time_hhmm(observation_time_est)} EST observation")
    print(f"{'='*80}")

    start_polling_time = datetime.now()

    while True:
        current_time = datetime.now()
        elapsed_minutes = (current_time - start_polling_time).total_seconds() / 60

        # Try the main observation time
        result = try_observation(observation_time_utc)
        if result:
            found_time, temp_fahrenheit, found_obs_time = result
            found_obs_time_est = utc_to_est(found_obs_time)
            print(f"\n{'='*80}")
            print(f"✓ FOUND {format_time_hhmm(found_obs_time_est)} Observation AT {format_time_hhmmss(found_time)}")
            if temp_fahrenheit is not None:
                print(f"✓ Temperature: {temp_fahrenheit:.1f}°F")
            print(f"{'='*80}\n")
            return found_time, temp_fahrenheit, found_obs_time

        print(f"[{format_time_hhmmss(current_time)}] Still 404 (Not Found) - Elapsed: {elapsed_minutes:.1f} min")

        # If we've been waiting more than 20 minutes, try 5-second intervals
        if elapsed_minutes >= 20:
            print(f"\n{'*'*80}")
            print(f"⚠ 20+ minutes elapsed. Trying 5-second intervals for next minute...")
            print(f"{'*'*80}")

            # Try observations at 5-second intervals for the next minute
            for seconds_offset in range(5, 122, 5):
                check_time = observation_time_utc + timedelta(seconds=seconds_offset)
                check_time_est = utc_to_est(check_time)

                print(f"Trying {check_time_est.strftime('%H:%M:%S')}...", end=" ")
                result = try_observation(check_time)

                if result:
                    found_time, temp_fahrenheit, found_obs_time = result
                    found_obs_time_est = utc_to_est(found_obs_time)
                    print(f"✓ FOUND!")
                    print(f"\n{'='*80}")
                    print(f"✓ FOUND {found_obs_time_est.strftime('%H:%M:%S')} Observation AT {format_time_hhmmss(found_time)}")
                    if temp_fahrenheit is not None:
                        print(f"✓ Temperature: {temp_fahrenheit:.1f}°F")
                    print(f"{'='*80}\n")
                    return found_time, temp_fahrenheit, found_obs_time
                else:
                    print("404")

            print("\nNo observations found in 5-second intervals. Skipping to next 5-minute interval.")
            return None, None, None

        # Wait 5 seconds before next check
        time.sleep(5)

def main():
    """Main loop to continuously check observations."""
    print("Starting continuous observation polling...")
    print(f"Results will be saved to: {OUTPUT_FILE}")
    print(f"Starting from: {STARTING_TIME.strftime('%Y-%m-%d %H:%M:%S')} UTC")

    current_observation_time = STARTING_TIME

    # Open file in append mode
    with open(OUTPUT_FILE, 'a') as f:
        while True:
            # Check for this observation
            found_time, temp_fahrenheit, found_obs_time = check_observation(current_observation_time)

            # If nothing was found (skipped due to 20-min timeout), move to next interval
            if found_time is None:
                print(f"⚠ Skipping - no observation found. Moving to next 5-minute interval.")
                current_observation_time += timedelta(minutes=5)
                continue

            # Convert observation time to EST (use the actual found observation time)
            observation_time_est = utc_to_est(found_obs_time)

            # Calculate delay in minutes
            delay_minutes = (found_time - observation_time_est).total_seconds() / 60

            # Log to file with temperature and delay
            if temp_fahrenheit is not None:
                log_entry = f"✓ FOUND {observation_time_est.strftime('%H:%M:%S')} Observation AT {format_time_hhmmss(found_time)} | Temp: {temp_fahrenheit:.1f}°F | Delay: {delay_minutes:.0f} min"
            else:
                log_entry = f"✓ FOUND {observation_time_est.strftime('%H:%M:%S')} Observation AT {format_time_hhmmss(found_time)} | Temp: N/A | Delay: {delay_minutes:.0f} min"

            f.write(log_entry + "\n\n")  # Add line break after each entry
            f.flush()  # Ensure it's written immediately

            print(f"Logged to file: {log_entry}")

            # Increment by 5 minutes for next observation
            current_observation_time += timedelta(minutes=5)

            print(f"\nMoving to next observation: {current_observation_time.strftime('%Y-%m-%d %H:%M:%S')} UTC")

if __name__ == "__main__":
    main()
