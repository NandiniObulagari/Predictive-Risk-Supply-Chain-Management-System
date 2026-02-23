import os
import sqlite3
import numpy as np
import pandas as pd
from datetime import timedelta


STAR_PATH = r"C:\Users\Chetana\OneDrive\Desktop\SCM\DATA\Cleaned_data\star_schema_final"
FACT_FILE = os.path.join(STAR_PATH, "fact_supplychain_cleaned.parquet")
OUTPUT_FILE = os.path.join(STAR_PATH, "fact_supplychain_cleaned_synthetic.parquet")
OUTPUT_CSV  = os.path.join(STAR_PATH, "fact_supplychain_cleaned_synthetic.csv")
DB_FILE     = os.path.join(STAR_PATH, "supply_chain_star.db")
DB_TABLE    = "fact_supplychain_cleaned"


df = pd.read_parquet(FACT_FILE)
df.columns = [c.lower().strip().replace(" ", "_") for c in df.columns]

df['date'] = pd.to_datetime(df['date'], errors='coerce')


rng = np.random.default_rng(42)

days = (df['date'].max() - df['date'].min()).days + 1

base = 500 + 300 * np.sin(np.linspace(0, 6*np.pi, days))  
noise = rng.normal(0, 100, days)
synthetic_ship_count = np.maximum(50, (base + noise).astype(int))

synthetic_speed = np.round(rng.normal(13, 1.5, days), 2)
synthetic_speed = np.clip(synthetic_speed, 8, 18)

storm = rng.choice([0,1,2,3], size=days, p=[0.8,0.12,0.06,0.02])

date_index = pd.date_range(df['date'].min(), df['date'].max())
synth_df = pd.DataFrame({
    'date': date_index,
    'ship_count_synth': synthetic_ship_count,
    'avg_ship_speed_synth': synthetic_speed,
    'storm_events_count_synth': storm
})

df = df.merge(synth_df, on='date', how='left')

for col, synth_col in [
    ('ship_count', 'ship_count_synth'),
    ('avg_ship_speed', 'avg_ship_speed_synth'),
    ('storm_events_count', 'storm_events_count_synth')
]:
    if col not in df.columns:
        df[col] = df[synth_col]
    else:
        df[col] = np.where(df[col].fillna(0)==0,
                           df[synth_col],
                           df[col])

df.drop(columns=['ship_count_synth','avg_ship_speed_synth','storm_events_count_synth'],
        inplace=True)

df.to_parquet(OUTPUT_FILE, index=False)
df.to_csv(OUTPUT_CSV, index=False)

if os.path.exists(DB_FILE):
    with sqlite3.connect(DB_FILE) as conn:
        df_sql = df.copy()
        df_sql.columns = [c.replace(" ", "_") for c in df_sql.columns]
        df_sql.to_sql(DB_TABLE, conn, if_exists="replace", index=False)
        print(f"SQLite table '{DB_TABLE}' updated with synthetic data.")

print(" Synthetic data written to:")
print("   ", OUTPUT_FILE)
print("   ", OUTPUT_CSV)
print("\nPreview:\n", df[['date','ship_count','avg_ship_speed','storm_events_count']].head(10))
