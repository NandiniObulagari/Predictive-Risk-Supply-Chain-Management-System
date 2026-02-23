# =============================================================
# ✅ SUPPLY CHAIN DISRUPTION ANALYSIS - AUTO COORD FIX VERSION
# =============================================================

import pandas as pd
import geopandas as gpd
import folium
from pathlib import Path
import matplotlib.pyplot as plt
import sys

# =============================================================
# 1️⃣ CONFIGURATION
# =============================================================

PROJECT_DIR = Path(r"C:/Users/Chetana/OneDrive/Desktop/SCM")
DATA_DIR = PROJECT_DIR / "DATA" / "Cleaned_data"
OUT_DIR = PROJECT_DIR / "models_and_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# =============================================================
# 2️⃣ SMART FILE DETECTION
# =============================================================

print("\n🔍 Scanning data folder for correct files...\n")

def find_file(keyword: str, ext=".csv"):
    for f in DATA_DIR.glob(f"*{keyword}*{ext}"):
        return f
    return None

LOGISTICS_FILE = find_file("dynamic_supply_chain_logistics")
PORTS_FILE = find_file("port_locations")
STORMS_FILE = find_file("stormevent_locations")

if not all([LOGISTICS_FILE, PORTS_FILE, STORMS_FILE]):
    print("❌ Missing one or more required CSVs.")
    sys.exit(1)

print("✅ All required files found!")
print(f"📄 Logistics: {LOGISTICS_FILE.name}")
print(f"📄 Ports: {PORTS_FILE.name}")
print(f"📄 Storms: {STORMS_FILE.name}\n")

# =============================================================
# 3️⃣ LOAD DATASETS
# =============================================================

print("📥 Loading datasets...")
log_df = pd.read_csv(LOGISTICS_FILE, low_memory=False)
ports_df = pd.read_csv(PORTS_FILE, low_memory=False)
storms_df = pd.read_csv(STORMS_FILE, low_memory=False)
print("✅ Datasets loaded successfully!")

# =============================================================
# 4️⃣ AUTO COORDINATE FIX FOR PORTS
# =============================================================

print("\n🧭 Checking for missing coordinates in Ports...")

if not {'latitude', 'longitude'}.issubset(ports_df.columns):
    print("⚠️ No lat/lon columns found. Adding them using locode mapping...")

    # Small sample of known port coordinates
    locode_coords = {
        "ESLCG": (43.3709, -8.3959),  # A Coruña, Spain
        "EGAKI": (31.3167, 30.0667),  # Abu Qir, Egypt
        # You can add more locodes here if needed
    }

    ports_df["latitude"] = ports_df["locode"].map(lambda x: locode_coords.get(x, (None, None))[0])
    ports_df["longitude"] = ports_df["locode"].map(lambda x: locode_coords.get(x, (None, None))[1])

    missing_coords = ports_df["latitude"].isna().sum()
    if missing_coords > 0:
        print(f"⚠️ {missing_coords} ports missing coordinates — please add them manually later.")
    else:
        print("✅ All port coordinates added successfully!")
else:
    print("✅ Latitude and longitude columns already exist.")

# Drop missing coordinates for safety
ports_df.dropna(subset=["latitude", "longitude"], inplace=True)
storms_df.dropna(subset=["latitude", "longitude"], inplace=True)

# =============================================================
# 5️⃣ CONVERT TO GEODATAFRAMES
# =============================================================

print("\n🌍 Converting to GeoDataFrames...")
ports_gdf = gpd.GeoDataFrame(
    ports_df,
    geometry=gpd.points_from_xy(ports_df.longitude, ports_df.latitude),
    crs="EPSG:4326"
)
storms_gdf = gpd.GeoDataFrame(
    storms_df,
    geometry=gpd.points_from_xy(storms_df.longitude, storms_df.latitude),
    crs="EPSG:4326"
)
print("✅ GeoDataFrames ready!")

# =============================================================
# 6️⃣ INTERACTIVE MAP (FOLIUM)
# =============================================================

print("\n🗺️ Creating interactive map...")

m = folium.Map(location=[20, 80], zoom_start=3, tiles="cartodb positron")

ports_layer = folium.FeatureGroup(name="Ports")
storms_layer = folium.FeatureGroup(name="Storm Events")

for _, row in ports_gdf.iterrows():
    folium.CircleMarker(
        location=[row.geometry.y, row.geometry.x],
        radius=5,
        color="blue",
        fill=True,
        fill_opacity=0.7,
        popup=f"{row['port_name']} ({row['country']})"
    ).add_to(ports_layer)

for _, row in storms_gdf.iterrows():
    folium.CircleMarker(
        location=[row.geometry.y, row.geometry.x],
        radius=3,
        color="red",
        fill=True,
        fill_opacity=0.6,
        popup=row.get("event_type", "Unknown")
    ).add_to(storms_layer)

ports_layer.add_to(m)
storms_layer.add_to(m)
folium.LayerControl().add_to(m)

map_path = OUT_DIR / "global_reroute_map.html"
m.save(map_path)
print(f"✅ Interactive map saved at: {map_path}")

# =============================================================
# 7️⃣ STATIC MAP
# =============================================================

print("\n📊 Generating static map...")
fig, ax = plt.subplots(figsize=(10, 6))
ports_gdf.plot(ax=ax, color="blue", label="Ports")
storms_gdf.plot(ax=ax, color="red", alpha=0.6, label="Storm Events")
plt.title("Ports vs Storm Events")
plt.legend()
plt.tight_layout()

static_path = OUT_DIR / "static_reroute_map.png"
plt.savefig(static_path)
plt.close(fig)
print(f"✅ Static map saved at: {static_path}")

# =============================================================
# ✅ DONE
# =============================================================
print("\n🎯 All tasks completed successfully!")
print(f"📂 Results available in: {OUT_DIR}")
