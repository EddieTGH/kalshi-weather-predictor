import requests
import pandas as pd
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

class BaseAPI():
    def __init__(self) -> None:
        self.token = os.getenv("NCDC_TOKEN")
        self.base_url = os.getenv("BASE_URL")
        self.headers = {
            "token": self.token
        }
        self.units = "standard"
        self.limit = 1000
        self.start_date = "2010-01-05"
        self.end_date = "2010-01-20"
    
    def parse_response_to_df(self, response) -> pd.DataFrame | None:
        if response.status_code == 200:
            data = response.json()
            if 'results' in data:
                # Convert to DataFrame for easier reading
                df = pd.DataFrame(data['results'])
                
                # Clean up the dataframe to show only relevant columns
                if 'value' in df.columns and 'date' in df.columns:
                    print(f"Successfully retrieved {len(df)} records.")
                    print(df[['date', 'datatype', 'value']].head(10)) # Show first 10 rows
                return df
            else:
                print("No data found for these parameters. Try a different date range.")
                return None
        else:
            print(f"Error: {response.status_code}, {response.text}")
            return None
        

    def get_GHCND_data(self):
        # Define the parameters
        params = {
            "datasetid": "GHCND",                 # Global Historical Climatology Network Daily
            "stationid": "GHCND:USW00003017",     # Denver International Airport
            "startdate": self.start_date,           # Adjust your start date (YYYY-MM-DD)
            "enddate": self.end_date,              # Adjust your end date
            "datatypeid": ["TMAX", "TMIN", "TAVG", "SNOW", "PRCP", "AWND"], # Specific temperature data types
            "units": self.units,                    # 'metric' (Celsius) or 'standard' (Fahrenheit)
            "limit": self.limit                         # Max records per request
        }

        # 2. MAKE THE REQUEST
        response = requests.get(self.base_url, headers=self.headers, params=params)

        # 3. PARSE & DISPLAY DATA
        df = self.parse_response_to_df(response)
        return df
    
    def get_NORMAL_DLY_data(self):
        params = {
            "datasetid": "NORMAL_DLY",            # Daily Normals dataset
            "stationid": "GHCND:USW00003017",     # Denver Intl Airport
            "startdate": self.start_date,
            "enddate": self.end_date,
            "datatypeid": [
                "DLY-TMAX-NORMAL",                # Normal High
                "DLY-TMIN-NORMAL",                # Normal Low
                # "DLY-TAVG-NORMAL"                # Doesn't always exist
                # "DLY-HTDD-NORMAL",               # Doesn't always exist
                # "DLY-PRCP-PCTALL-GE001HI"         # % Chance of Precip >= 0.01 inches
            ],
            "units": self.units,                  # Normals are often consumed in Fahrenheit (Standard)
            "limit": self.limit
        }
        
        # 2. MAKE THE REQUEST
        response = requests.get(self.base_url, headers=self.headers, params=params)

        # 3. PARSE & DISPLAY DATA
        df = self.parse_response_to_df(response)
        return df

# Running main
if __name__ == "__main__":
    api = BaseAPI()
    result_df = api.get_GHCND_data()
    result_df = api.get_NORMAL_DLY_data()