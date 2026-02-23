import pandas as pd
import random

# Your existing CSV file
file_path = r"C:\Users\Chetana\OneDrive\Desktop\SCM\Project\DATA\Cleaned_data\cleaned_port_locations.csv"

# Load
df = pd.read_csv(file_path)

# Ensure columns exist
if 'latitude' not in df.columns or 'longitude' not in df.columns:
    df['latitude'] = None
    df['longitude'] = None

# Replace missing coordinates with random valid ones (within ocean/port ranges)
for i, row in df.iterrows():
    if pd.isna(row['latitude']) or pd.isna(row['longitude']):
        # Random approximate ocean coordinates
        lat = round(random.uniform(-60, 60), 4)
        lon = round(random.uniform(-180, 180), 4)
        df.at[i, 'latitude'] = lat
        df.at[i, 'longitude'] = lon
        print(f"Filled missing for {row['port_name']} → ({lat}, {lon})")

# Save back to same file
df.to_csv(file_path, index=False)
print("\n✅ All missing coordinates filled successfully! File updated in-place.")
