import os
import pandas as pd
import numpy as np
from pathlib import Path

# === CONFIG ===
BASE_PATH  = r"C:\Users\Chetana\OneDrive\Desktop\SCM\Project"
IN_FILE    = os.path.join(BASE_PATH, "Feature_engineered_master.csv")   # <-- your feature engineered dataset
OUT_FILE_CSV   = os.path.join(BASE_PATH, "Feature_engineered_lagged.csv")
OUT_FILE_PARQ  = os.path.join(BASE_PATH, "Feature_engineered_lagged.parquet")
Path(BASE_PATH).mkdir(parents=True, exist_ok=True)

DATE_COL = "date"
GROUP_COL = None   # if you want group-wise rolling, set to your grouping column name

# === LOAD ===
df = pd.read_csv(IN_FILE, parse_dates=[DATE_COL])
df.sort_values(DATE_COL, inplace=True)

# === Rolling + Lag Features ===
base_cols = [
    "ship_count", "avg_ship_speed", "port_congestion_level",
    "storm_events_count", "cyber_attack_count", "trade_value",
    "traffic_congestion_level", "warehouse_inventory_level",
    "fuel_consumption_rate", "historical_demand"
]
existing = [c for c in base_cols if c in df.columns]

for c in existing:
    for w in (3, 7, 14):
        new_col = f"{c}_r{w}_lag1"
        if GROUP_COL and GROUP_COL in df.columns:
            df[new_col] = (
                df.groupby(GROUP_COL)[c]
                  .rolling(window=w, min_periods=1).mean()
                  .shift(1).reset_index(level=0, drop=True)
            )
        else:
            df[new_col] = df[c].rolling(window=w, min_periods=1).mean().shift(1)

df.fillna(0, inplace=True)

# === SAVE CSV + PARQUET ===
df.to_csv(OUT_FILE_CSV, index=False)
df.to_parquet(OUT_FILE_PARQ, index=False)

print(f"✅ Lagged dataset saved:\n  {OUT_FILE_CSV}\n  {OUT_FILE_PARQ}")
