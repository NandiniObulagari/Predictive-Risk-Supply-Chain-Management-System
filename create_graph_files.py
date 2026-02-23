"""
Create two graph datasets (presentation-size demo):
1. trade_graph_*  : port-to-port trade network
2. logistics_graph_* : vehicle / storm / ship risk network
Outputs: CSV and Parquet saved to models_and_outputs/
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime

# ---------------------------------------------------------------------
# Paths  (adjust only if your folder names differ)
# ---------------------------------------------------------------------
PROJECT_DIR = Path(r"C:/Users/Chetana/OneDrive/Desktop/SCM/Project")
DATA_DIR    = Path(r"C:/Users/Chetana/OneDrive/Desktop/SCM/DATA/Cleaned_data")
OUT_DIR     = PROJECT_DIR / "models_and_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def read_clean_csv(name: str) -> pd.DataFrame:
    """Read CSV with UTF-8 and fallback to latin1 if needed."""
    f = DATA_DIR / name
    try:
        return pd.read_csv(f, encoding="utf-8")
    except UnicodeDecodeError:
        return pd.read_csv(f, encoding="latin1")


# ---------------------------------------------------------------------
# 1) TRADE GRAPH
# ---------------------------------------------------------------------
ports = read_clean_csv("cleaned_port_locations.csv")
trade = read_clean_csv("cleaned_trade_exports.csv")
# ships optional – used only if you later join ship info
ships = read_clean_csv("ships_data_cleaned.csv")

# Nodes: unique ports
trade_nodes = ports.drop_duplicates(subset="port_name").reset_index(drop=True)
trade_nodes.to_csv(OUT_DIR / "trade_graph_nodes.csv", index=False)
trade_nodes.to_parquet(OUT_DIR / "trade_graph_nodes.parquet", index=False)

# Edges: trade flows (Country acts as destination proxy)
trade_edges = trade.rename(columns={
    "Country": "destination_port",
    "Transport_Mode": "mode",
    "Value": "trade_value"
})
trade_edges["source_port"] = "Global"        # placeholder when origin is unknown
trade_edges = trade_edges[[
    "source_port", "destination_port", "trade_value", "mode", "Commodity", "Year"
]]
trade_edges.to_csv(OUT_DIR / "trade_graph_edges.csv", index=False)
trade_edges.to_parquet(OUT_DIR / "trade_graph_edges.parquet", index=False)

print("✅ Trade graph files saved to:", OUT_DIR)

# ---------------------------------------------------------------------
# 2) LOGISTICS GRAPH  (demo size for presentation)
# ---------------------------------------------------------------------
logistics = read_clean_csv("cleaned_dynamic_supply_chain_logistics.csv")
storms    = read_clean_csv("cleaned_stormevent_locations.csv")
ais       = pd.read_parquet(DATA_DIR / "ais_data_cleaned.parquet")

# ---- Vehicle nodes ----
vehicle_nodes = logistics[[
    "vehicle_gps_latitude",
    "vehicle_gps_longitude",
    "disruption_likelihood_score"
]].copy()
vehicle_nodes["node_type"] = "vehicle"
vehicle_nodes.rename(columns={
    "vehicle_gps_latitude": "lat",
    "vehicle_gps_longitude": "lon",
    "disruption_likelihood_score": "risk_score"
}, inplace=True)

# ---- Storm nodes ----
storm_nodes = storms[["latitude", "longitude", "location"]].copy()
storm_nodes["node_type"] = "storm"
storm_nodes.rename(columns={
    "latitude": "lat",
    "longitude": "lon",
    "location": "risk_score"
}, inplace=True)

# ---- AIS ship nodes (sample only for demo) ----
ais_nodes = ais[["LAT", "LON", "VesselName"]].head(200).copy()   # small subset
ais_nodes["node_type"] = "ship"
ais_nodes.rename(columns={
    "LAT": "lat",
    "LON": "lon",
    "VesselName": "risk_score"   # store vessel name in risk_score col for display
}, inplace=True)

# Combine all node types
log_nodes = pd.concat([vehicle_nodes, storm_nodes, ais_nodes], ignore_index=True)
log_nodes.reset_index(inplace=True)
log_nodes.rename(columns={"index": "node_id"}, inplace=True)

# ---- Demo edges: randomly connect vehicles to storms (limit 10 per vehicle) ----
edges = []
rng = np.random.default_rng(seed=42)
for v_idx in vehicle_nodes.index:
    sample_links = rng.choice(len(storm_nodes),
                              size=min(10, len(storm_nodes)),
                              replace=False)
    for s_idx in sample_links:
        edges.append({
            "source_node": v_idx,
            "target_node": len(vehicle_nodes) + s_idx,
            "timestamp": datetime.utcnow(),
            "risk_score": vehicle_nodes.loc[v_idx, "risk_score"]
        })
log_edges = pd.DataFrame(edges)

# ---- Save logistics graph ----
# Ensure Parquet type consistency
log_nodes["risk_score"] = log_nodes["risk_score"].astype(str)
log_edges["risk_score"] = log_edges["risk_score"].astype(str)

log_nodes.to_csv(OUT_DIR / "logistics_graph_nodes.csv", index=False)
log_nodes.to_parquet(OUT_DIR / "logistics_graph_nodes.parquet", index=False)
log_edges.to_csv(OUT_DIR / "logistics_graph_edges.csv", index=False)
log_edges.to_parquet(OUT_DIR / "logistics_graph_edges.parquet", index=False)

print("🎯 Demo logistics graph saved to:", OUT_DIR)
print("✅ Presentation-ready graph datasets created successfully.")
