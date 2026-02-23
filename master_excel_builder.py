import os
import pandas as pd

BASE = r"C:\Users\Chetana\OneDrive\Desktop\SCM\DATA\Cleaned_data\star_schema_final"

# 👉 use the synthetic fact file with ship_count & avg_ship_speed
FACT_FILE = os.path.join(BASE, "fact_supplychain_cleaned_synthetic.parquet")

OUTPUT_XLSX = os.path.join(BASE, "master_supplychain_dataset.xlsx")
OUTPUT_CSV  = os.path.join(BASE, "master_supplychain_dataset.csv")
OUTPUT_PARQ = os.path.join(BASE, "master_supplychain_dataset.parquet")

def safe_read(path):
    if not os.path.exists(path):
        print(f"⚠️ Missing: {path}")
        return None
    if path.lower().endswith(".parquet"):
        return pd.read_parquet(path)
    return pd.read_csv(path, low_memory=False)

print("Loading fact table from:", FACT_FILE)
fact = safe_read(FACT_FILE)
if fact is None:
    raise SystemExit("❌ Fact file not found or empty.")
print("Fact rows:", len(fact))

# --- collect dimension tables ---
dims = {}
for dim in ["dim_country","dim_ports","dim_ships","dim_storms","dim_cyber","dim_erp"]:
    for ext in [".csv",".parquet"]:
        fpath = os.path.join(BASE, dim + ext)
        if os.path.exists(fpath):
            df = safe_read(fpath)
            if df is not None:
                dims[dim] = df
            break

print("Loaded dimension tables:", list(dims.keys()))

# --- Save Excel with each sheet ---
with pd.ExcelWriter(OUTPUT_XLSX, engine="xlsxwriter") as writer:
    fact.to_excel(writer, sheet_name="fact_supplychain", index=False)
    for name, df in dims.items():
        # Excel sheet names max 31 chars
        sheet_name = name[:31]
        df.to_excel(writer, sheet_name=sheet_name, index=False)
print("✅ Excel Master written:", OUTPUT_XLSX)

# --- Combined CSV & Parquet for ML (fact + minimal joins) ---
fact.to_csv(OUTPUT_CSV, index=False)
fact.to_parquet(OUTPUT_PARQ, index=False)
print("✅ CSV Master written:", OUTPUT_CSV)
print("✅ Parquet Master written:", OUTPUT_PARQ)
