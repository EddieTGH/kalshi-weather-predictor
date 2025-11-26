import re
from datetime import datetime, timedelta

INPUT_FILE = "observation_times.txt"
OUTPUT_FILE = "observation_times_mst.txt"

def convert_time_to_mst(time_str):
    """Convert a time string from EST to MST (subtract 2 hours)"""
    # Handle both HH:MM and HH:MM:SS formats
    if len(time_str.split(':')) == 3:
        # HH:MM:SS format
        time_obj = datetime.strptime(time_str, "%H:%M:%S")
    else:
        # HH:MM format
        time_obj = datetime.strptime(time_str, "%H:%M")

    # Subtract 2 hours for MST (EST is UTC-5, MST is UTC-7)
    mst_time = time_obj - timedelta(hours=2)

    # Return in the same format as input
    if len(time_str.split(':')) == 3:
        return mst_time.strftime("%H:%M:%S")
    else:
        return mst_time.strftime("%H:%M")

def convert_line(line):
    """Convert a single log line from EST to MST"""
    line = line.strip()

    # Skip empty lines or separator lines
    if not line or line.startswith('---'):
        return line

    # Pattern to match the log format
    # ✓ FOUND 16:50 Observation AT 17:13:42 | Temp: 39.2°F | Delay: 24 mins
    pattern = r'✓ FOUND (\d{2}:\d{2}(?::\d{2})?) Observation AT (\d{2}:\d{2}:\d{2}) \| Temp: (.+?) \| Delay: (\d+) min'

    match = re.match(pattern, line)
    if match:
        obs_time_str = match.group(1)
        found_time_str = match.group(2)
        temp = match.group(3)
        delay = match.group(4)

        # Convert both times to MST
        obs_time_mst = convert_time_to_mst(obs_time_str)
        found_time_mst = convert_time_to_mst(found_time_str)

        # Reconstruct the line with MST times
        return f"✓ FOUND {obs_time_mst} Observation AT {found_time_mst} | Temp: {temp} | Delay: {delay} min"

    return line

def main():
    print(f"Converting {INPUT_FILE} from EST to MST...")

    with open(INPUT_FILE, 'r') as infile, open(OUTPUT_FILE, 'w') as outfile:
        lines_converted = 0
        for line in infile:
            converted_line = convert_line(line)
            outfile.write(converted_line + '\n')
            if converted_line.startswith('✓ FOUND'):
                lines_converted += 1

    print(f"Conversion complete!")
    print(f"Converted {lines_converted} observation lines")
    print(f"Output saved to: {OUTPUT_FILE}")
    print(f"\nYou can now replace {INPUT_FILE} with {OUTPUT_FILE} if desired.")

if __name__ == "__main__":
    main()
