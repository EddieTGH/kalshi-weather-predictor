import requests
import time
from datetime import datetime, timedelta

# Configuration
STATION = "KDEN"
BASE_URL = "https://api.weather.gov/stations/{}/observations/{}"
OUTPUT_FILE = "observation_times.txt"

# Starting observation time (UTC)
STARTING_TIME = datetime(2025, 11, 25, 21, 45, 0)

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

def check_observation(observation_time_utc):
    """
    Poll a specific observation endpoint until it becomes available.
    Returns the timestamp when it was found and the temperature in Fahrenheit.
    """
    # Format the observation time for the URL
    observation_time_str = observation_time_utc.strftime("%Y-%m-%dT%H:%M:%S+00:00")
    endpoint = BASE_URL.format(STATION, observation_time_str)

    # Convert to EST for display
    observation_time_est = utc_to_est(observation_time_utc)

    print(f"\n{'='*80}")
    print(f"Now polling for: {format_time_hhmm(observation_time_est)} EST observation")
    print(f"Endpoint: {endpoint}")
    print(f"{'='*80}")

    while True:
        try:
            response = requests.get(endpoint)
            current_time = datetime.now()

            if response.status_code == 404:
                print(f"[{format_time_hhmmss(current_time)}] Still 404 (Not Found)")
            else:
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

                    print(f"\n{'='*80}")
                    print(f"✓ FOUND {format_time_hhmm(observation_time_est)} Observation AT {format_time_hhmmss(current_time)}")
                    if temp_fahrenheit is not None:
                        print(f"✓ Temperature: {temp_fahrenheit:.1f}°F ({temp_celsius}°C)")
                    print(f"{'='*80}\n")
                    return current_time, temp_fahrenheit
                else:
                    print(f"[{format_time_hhmmss(current_time)}] Returned 404 error in JSON")

        except requests.exceptions.RequestException as e:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] Error: {e}")
        except Exception as e:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] Unexpected error: {e}")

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
            found_time, temp_fahrenheit = check_observation(current_observation_time)

            # Convert to EST for logging
            observation_time_est = utc_to_est(current_observation_time)

            # Log to file with temperature
            if temp_fahrenheit is not None:
                log_entry = f"✓ FOUND {format_time_hhmm(observation_time_est)} Observation AT {format_time_hhmmss(found_time)} | Temp: {temp_fahrenheit:.1f}°F"
            else:
                log_entry = f"✓ FOUND {format_time_hhmm(observation_time_est)} Observation AT {format_time_hhmmss(found_time)} | Temp: N/A"

            f.write(log_entry + "\n")
            f.flush()  # Ensure it's written immediately

            print(f"Logged to file: {log_entry}")

            # Increment by 5 minutes for next observation
            current_observation_time += timedelta(minutes=5)

            print(f"\nMoving to next observation: {current_observation_time.strftime('%Y-%m-%d %H:%M:%S')} UTC")

if __name__ == "__main__":
    main()
