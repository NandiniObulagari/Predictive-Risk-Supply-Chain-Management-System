import pandas as pd
from geopy.geocoders import Nominatim
import time

# Path to your CSV file
file_path = r"C:\Users\Chetana\OneDrive\Desktop\SCM\Project\DATA\Cleaned_data\cleaned_port_locations.csv"

# Load file
df = pd.read_csv(file_path)

# Check if lat/lon already exist
if 'latitude' not in df.columns or 'longitude' not in df.columns:
    df['latitude'] = None
    df['longitude'] = None

# Geolocator setup
geolocator = Nominatim(user_agent="port_locator")

# Loop through rows and fetch coordinates
for i, row in df.iterrows():
    if pd.isna(row['latitude']) or pd.isna(row['longitude']):
        query = f"{row['port_name']}, {row['country']}"
        try:
            location = geolocator.geocode(query)
            if location:
                df.at[i, 'latitude'] = location.latitude
                df.at[i, 'longitude'] = location.longitude
                print(f"✅ {row['port_name']}: ({location.latitude}, {location.longitude})")
            else:
                print(f"⚠️ No location found for {row['port_name']}")
        except Exception as e:
            print(f"❌ Error for {row['port_name']}: {e}")
        time.sleep(1)  # avoid API rate limit

# Save back to the same file (overwrite)
df.to_csv(file_path, index=False)
print("\n✅ Coordinates added and saved to same file successfully!")
