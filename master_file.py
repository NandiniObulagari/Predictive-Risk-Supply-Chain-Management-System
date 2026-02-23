import pandas as pd
import glob, os

DATA_PATH = r"C:\Users\Chetana\OneDrive\Desktop\SCM\DATA"
OUT_FILE = os.path.join(DATA_PATH, "Master_SupplyChain_Data.csv")

# --- Step 1: Define Master Columns for 7 Factors ---
master_df = pd.DataFrame(columns=[
    "date", "region", "port_name", "locode",
    # 1️⃣ Transportation & Logistics
    "ship_count", "avg_ship_speed", "port_congestion_level", "avg_fuel_consumption",
    # 2️⃣ Natural & Environmental
    "weather_condition_severity", "storm_flag", "flood_alert", "temperature",
    # 3️⃣ Political & Geopolitical
    "event_type", "event_severity_score", "region_conflict_count",
    # 4️⃣ Economic & Market
    "commodity_trade_value", "transport_mode", "global_demand_index", "shipping_costs",
    # 5️⃣ Operational & Business
    "warehouse_inventory_level", "loading_unloading_time",
    "order_fulfillment_status", "supplier_reliability_score",
    # 6️⃣ Technology & Cyber
    "cyberattack_flag", "attack_type", "incident_severity",
    # 7️⃣ Social & Health
    "covid_cases", "covid_new_cases", "protests_count", "migration_index",
    # Target column
    "disruption_flag", "risk_score"
])

# --- Step 2: Load and Aggregate Each Dataset ---
def safe_read_csv(path, **kwargs):
    try:
        return pd.read_csv(path, **kwargs)
    except Exception as e:
        print(f"⚠️ Could not load {path}: {e}")
        return pd.DataFrame()

# Example 1: AIS / Shipping data
ais = safe_read_csv(os.path.join(DATA_PATH, "ais_data_all.csv"))
if not ais.empty:
    ais['BaseDateTime'] = pd.to_datetime(ais['BaseDateTime'], errors="coerce")
    ais_summary = ais.groupby(ais['BaseDateTime'].dt.date).agg(
        ship_count=('MMSI','nunique'),
        avg_ship_speed=('SOG','mean')
    ).reset_index().rename(columns={'BaseDateTime':'date'})
    master_df = pd.merge(master_df, ais_summary, on="date", how="outer")

# Example 2: Conflict / Political data
conflicts = safe_read_csv(os.path.join(DATA_PATH, "asia_conflict.csv"))
if not conflicts.empty:
    conflicts['event_date'] = pd.to_datetime(conflicts['event_date'], errors="coerce")
    conflict_summary = conflicts.groupby(conflicts['event_date'].dt.date).agg(
        region_conflict_count=('event_id_no_cnty','count'),
        event_severity_score=('fatalities','sum')
    ).reset_index().rename(columns={'event_date':'date'})
    master_df = pd.merge(master_df, conflict_summary, on="date", how="outer")

# Example 3: Covid data (Social & Health)
covid = safe_read_csv(os.path.join(DATA_PATH, "day_wise.csv"))
if not covid.empty:
    covid['Date'] = pd.to_datetime(covid['Date'], errors="coerce")
    covid_summary = covid[['Date','Confirmed','New cases']].rename(
        columns={'Date':'date','Confirmed':'covid_cases','New cases':'covid_new_cases'}
    )
    master_df = pd.merge(master_df, covid_summary, on="date", how="outer")

# Example 4: Dynamic Supply Chain Logistics (Operational & Business)
dyn = safe_read_csv(os.path.join(DATA_PATH, "dynamic_supplychainlogistics_dataset.csv"))
if not dyn.empty:
    dyn['timestamp'] = pd.to_datetime(dyn['timestamp'], errors="coerce")
    dyn_summary = dyn.groupby(dyn['timestamp'].dt.date).agg(
        port_congestion_level=('port_congestion_level','mean'),
        avg_fuel_consumption=('fuel_consumption_rate','mean'),
        warehouse_inventory_level=('warehouse_inventory_level','mean'),
        loading_unloading_time=('loading_unloading_time','mean'),
        supplier_reliability_score=('supplier_reliability_score','mean'),
        shipping_costs=('shipping_costs','mean')
    ).reset_index().rename(columns={'timestamp':'date'})
    master_df = pd.merge(master_df, dyn_summary, on="date", how="outer")

# Example 5: Technology / Cyber Attacks
cyber = safe_read_csv(os.path.join(DATA_PATH, "supply_chain_cloud_attack.csv"))
if not cyber.empty:
    cyber['event_time'] = pd.to_datetime(cyber['event_time'], errors="coerce")
    cyber_summary = cyber.groupby(cyber['event_time'].dt.date).agg(
        cyberattack_flag=('is_supply_chain_attack','max'),
        attack_type=('attack_type',lambda x: x.mode().iloc[0] if len(x)>0 else None)
    ).reset_index().rename(columns={'event_time':'date'})
    master_df = pd.merge(master_df, cyber_summary, on="date", how="outer")

# --- Step 3: Clean Final Dataset ---
master_df.sort_values(by="date", inplace=True)
master_df.fillna(0, inplace=True)

# --- Step 4: Save Final Master Dataset ---
master_df.to_csv(OUT_FILE, index=False)
print(f"✅ MASTER DATASET CREATED: {OUT_FILE}")
print(f"🔢 Final Shape: {master_df.shape[0]} rows × {master_df.shape[1]} columns")
