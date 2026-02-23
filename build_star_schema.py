
import os
import glob
import shutil
import sqlite3
import re
import warnings
from datetime import datetime
import traceback
import numpy as np
import pandas as pd
import logging

logging.basicConfig(level=logging.INFO, format="%(message)s")
warnings.filterwarnings("ignore", category=UserWarning)

CANDIDATE_DATA_FOLDERS = [
    r"C:\Users\Chetana\OneDrive\Desktop\SCM\DATA\Cleaned_data",
    r"C:\Users\Chetana\OneDrive\Desktop\SCM\DATA\cleaned_data",
    r"./Cleaned_data",
    r"./cleaned_data",
]
STAR_SUBDIR = "star_schema"
REMOVE_OLD = True  

DATA_PATH = None
for p in CANDIDATE_DATA_FOLDERS:
    if os.path.exists(p):
        DATA_PATH = p
        break
if DATA_PATH is None:
    raise SystemExit("ERROR: Cleaned_data folder not found. Update CANDIDATE_DATA_FOLDERS or path.")

STAR_PATH = os.path.join(DATA_PATH, STAR_SUBDIR)
DB_FILE = os.path.join(STAR_PATH, "supply_chain_star.db")

if REMOVE_OLD and os.path.exists(STAR_PATH):
    logging.info(f"Removing old star schema folder: {STAR_PATH}")
    shutil.rmtree(STAR_PATH)
os.makedirs(STAR_PATH, exist_ok=True)

conn = sqlite3.connect(DB_FILE)


# Utilities
def try_load_file(path):
    try:
        p = str(path)
        if p.lower().endswith((".parquet", ".pq")):
            return pd.read_parquet(p)
        if p.lower().endswith((".xls", ".xlsx")):
            try:
                return pd.read_excel(p, engine="openpyxl")
            except Exception:
                return pd.read_excel(p)

        encs = ["utf-8", "latin1", "cp1252"]
        for enc in encs:
            try:
                return pd.read_csv(p, encoding=enc, engine="python", sep=None)
            except Exception:
                try:
                    return pd.read_csv(p, encoding=enc)
                except Exception:
                    continue
        return pd.read_csv(p, encoding="latin1", on_bad_lines="warn")
    except Exception as e:
        logging.debug(f"try_load_file failed for {path}: {e}")
        return None


def load_any(candidates):
    for cand in candidates:
        # expand glob relative to DATA_PATH
        if "*" in cand or "?" in cand:
            matches = sorted(glob.glob(os.path.join(DATA_PATH, cand)))
            for m in matches:
                df = try_load_file(m)
                if df is not None:
                    logging.info(f"Loaded: {os.path.basename(m)}")
                    return df, m
        else:
            p = os.path.join(DATA_PATH, cand)
            if os.path.exists(p):
                df = try_load_file(p)
                if df is not None:
                    logging.info(f"Loaded: {os.path.basename(p)}")
                    return df, p
            # maybe the candidate is already a full path
            if os.path.exists(cand):
                df = try_load_file(cand)
                if df is not None:
                    logging.info(f"Loaded: {os.path.basename(cand)}")
                    return df, cand
    return None, None


def sanitize_columns(df):
    df = df.copy()
    new_cols = []
    for c in df.columns:
        s = str(c)
        s = s.strip()
        s = re.sub(r"[^\w]+", "_", s)  
        s = s.strip("_").lower()
        if s == "":
            s = "col"
        new_cols.append(s)
    unique = {}
    final = []
    for name in new_cols:
        if name in unique:
            unique[name] += 1
            final_name = f"{name}_{unique[name]}"
        else:
            unique[name] = 0
            final_name = name
        final.append(final_name)
    df.columns = final
    return df


def ensure_date_col(df):
    df = df.copy()
    cands = [c for c in df.columns if ("date" in c or "time" in c)]
    for c in cands:
        try:
            ser = pd.to_datetime(df[c], errors="coerce")
            if ser.notna().sum() > 0:
                df["date"] = ser.dt.date
                return df, c
        except Exception:
            pass
    for c in df.columns[:3]:
        try:
            ser = pd.to_datetime(df[c], errors="coerce")
            if ser.notna().sum() > 0:
                df["date"] = ser.dt.date
                return df, c
        except Exception:
            pass
    
    return df, None


def dedupe_columns_for_sql(cols):
    out = []
    seen = {}
    for c in cols:
        base = str(c)
        if base in seen:
            seen[base] += 1
            out.append(f"{base}_dup{seen[base]}")
        else:
            seen[base] = 0
            out.append(base)
    return out


def safe_save(df, name):
    if df is None or (isinstance(df, pd.DataFrame) and (df.empty or df.shape[1] == 0)):
        logging.info(f" Skipping save for {name} (empty).")
        return
    csv_path = os.path.join(STAR_PATH, f"{name}.csv")
    pq_path = os.path.join(STAR_PATH, f"{name}.parquet")
    try:
        df.to_csv(csv_path, index=False)
        logging.info(f"  -> saved csv: {csv_path}")
    except Exception as e:
        logging.info(f"   CSV save failed for {name}: {e}")
    try:
        df.to_parquet(pq_path, index=False)
        logging.info(f"  -> saved parquet: {pq_path}")
    except Exception:
        logging.info(f"  (parquet write skipped for {name} — install pyarrow/fastparquet to enable)")

    df_sql = df.copy()
    safe_cols = [re.sub(r"[^\w]+", "_", str(c)).lower().strip("_") or "col" for c in df_sql.columns]
    safe_cols = dedupe_columns_for_sql(safe_cols)
    df_sql.columns = safe_cols
    try:
        df_sql.to_sql(name, conn, if_exists="replace", index=False)
        logging.info(f"  -> written to SQLite table: {name}")
    except Exception as e:
        logging.info(f"   to_sql failed for {name}: {e}")

def build_dim_country():
    candidates = [
        "cleaned_worldometer_data.csv", "cleaned_worldometer_data.parquet", "cleaned_worldometer_data.csv",
        "cleaned_country_wise_latest.csv", "country_wise_latest.csv", "*worldometer*"
    ]
    df, p = load_any(candidates)
    if df is None:
        logging.info("⚠️ No country/world file found.")
        return pd.DataFrame()
    df = sanitize_columns(df)
    country_col = next((c for c in df.columns if "country" in c), df.columns[0])
    pop_col = next((c for c in df.columns if "pop" in c), None)
    continent_col = next((c for c in df.columns if "continent" in c), None)
    who_col = next((c for c in df.columns if "who" in c), None)
    keep = [country_col] + [c for c in (pop_col, continent_col, who_col) if c]
    dim = df[keep].drop_duplicates().rename(columns={country_col: "country"})
    dim = dim.rename(columns={pop_col: "population"} if pop_col else {})
    if "population" not in dim.columns:
        dim["population"] = None
    if "continent" not in dim.columns:
        dim["continent"] = None
    if "who_region" not in dim.columns and who_col:
        dim = dim.rename(columns={who_col: "who_region"})
    if "who_region" not in dim.columns:
        dim["who_region"] = None
    dim = dim.drop_duplicates(subset=["country"]).reset_index(drop=True)
    dim["country_id"] = range(1, len(dim) + 1)
    cols = ["country_id", "country", "population", "continent", "who_region"]
    for c in cols:
        if c not in dim.columns:
            dim[c] = None
    return dim[cols]


def build_dim_ports():
    candidates = ["cleaned_port_locations.csv", "cleaned_port_locations.parquet", "*port_locations*"]
    df, p = load_any(candidates)
    if df is None:
        logging.info("⚠️ No port locations file found.")
        return pd.DataFrame()
    df = sanitize_columns(df)
    country_col = next((c for c in df.columns if "country" in c), None)
    port_col = next((c for c in df.columns if "port" in c), None)
    locode_col = next((c for c in df.columns if "locode" in c), None)
    if not port_col:
        cols = df.columns.tolist()
        if len(cols) >= 2:
            port_col = cols[1]
        else:
            port_col = cols[0]
    keep = []
    if country_col:
        keep.append(country_col)
    keep.append(port_col)
    if locode_col:
        keep.append(locode_col)
    dim = df[keep].drop_duplicates().reset_index(drop=True)
    rename_map = {}
    if country_col:
        rename_map[country_col] = "country"
    rename_map[port_col] = "port_name"
    if locode_col:
        rename_map[locode_col] = "locode"
    dim = dim.rename(columns=rename_map)
    dim["port_id"] = range(1, len(dim) + 1)
    cols = ["port_id", "country", "port_name"]
    if "locode" in dim.columns:
        cols.append("locode")
    for c in cols:
        if c not in dim.columns:
            dim[c] = None
    return dim[cols]


def build_dim_ships():
    candidates = ["ships_data_cleaned.csv", "cleaned_ship_data.csv", "*ship*clean*"]
    df, p = load_any(candidates)
    if df is None:
        logging.info("⚠️ No ship file found.")
        return pd.DataFrame()
    df = sanitize_columns(df)
    company = next((c for c in df.columns if "company" in c), None)
    ship_name = next((c for c in df.columns if c.endswith("ship_name") or ("ship" in c and "name" in c)), None)
    built = next((c for c in df.columns if "built" in c or "year" in c), None)
    gt = next((c for c in df.columns if "gt" == c or "gross" in c), next((c for c in df.columns if "gt" in c), None))
    dwt = next((c for c in df.columns if "dwt" in c or "deadweight" in c), None)
    cols_map = {}
    if company: cols_map[company] = "company_name"
    if ship_name: cols_map[ship_name] = "ship_name"
    if built: cols_map[built] = "built_year"
    if gt: cols_map[gt] = "gross_tonnage"
    if dwt: cols_map[dwt] = "deadweight_tonnage"
    if not cols_map:
        cols_map[df.columns[0]] = "company_name"
        if len(df.columns) > 1:
            cols_map[df.columns[1]] = "ship_name"
    dim = df[list(cols_map.keys())].rename(columns=cols_map).drop_duplicates().reset_index(drop=True)
    dim["ship_id"] = range(1, len(dim) + 1)
    return dim


def build_dim_storms():
    candidates = find_files_with_pattern = ["*storm*", "*Storm*"]
    files = []
    for pat in candidates:
        files.extend(sorted(glob.glob(os.path.join(DATA_PATH, pat))))
    parts = []
    for f in files:
        df = try_load_file(f)
        if df is not None:
            df = sanitize_columns(df)
            parts.append(df)
            logging.info(f"  + storm file: {os.path.basename(f)} rows={len(df)}")
    if not parts:
        logging.info("⚠️ No storm files found.")
        return pd.DataFrame()
    storms = pd.concat(parts, ignore_index=True, sort=False)
    storms = sanitize_columns(storms)
    col_map = {}
    for c in storms.columns:
        if "yearmonth" in c or "year_month" in c:
            col_map["yearmonth"] = c
        if c.endswith("event_id") or "event_id" in c:
            col_map["event_id"] = c
        if "location" in c:
            col_map["location"] = c
        if "latitude" in c:
            col_map["latitude"] = c
        if "longitude" in c:
            col_map["longitude"] = c
    keep_cols = [v for v in col_map.values()]
    if not keep_cols:
        keep_cols = list(storms.columns[:5])
    storms_sub = storms[keep_cols].drop_duplicates().reset_index(drop=True)
    if "yearmonth" in col_map:
        ym = storms_sub[col_map["yearmonth"]].astype(str)
        def ym_to_date(x):
            x = re.sub(r"\D+", "", str(x))
            if len(x) >= 6:
                try:
                    return datetime.strptime(x[:6], "%Y%m").date()
                except Exception:
                    return None
            return None
        storms_sub["date"] = ym.apply(ym_to_date)
    else:
        storms_sub, used = ensure_date_col(storms_sub)
    storms_sub = storms_sub.reset_index(drop=True)
    storms_sub["storm_id"] = range(1, len(storms_sub) + 1)
    return storms_sub


def build_dim_cyber():
    candidates = ["cleaned_supply_chain_attacks.csv", "supply_chain_cloud_attacks_dataset.csv", "*supply_chain*attack*"]
    df, p = load_any(candidates)
    if df is None:
        logging.info("⚠️ No cyber file found.")
        return pd.DataFrame()
    df = sanitize_columns(df)
    df, used = ensure_date_col(df)
    keep = ["date"] + [c for c in df.columns if any(k in c for k in ("attack", "commit", "confidence", "is_supply_chain_attack", "region"))]
    keep = [c for c in keep if c in df.columns]
    df2 = df[keep].drop_duplicates().reset_index(drop=True)
    df2["cyber_id"] = range(1, len(df2) + 1)
    return df2


def build_dim_erp():
    candidates = ["cleaned_erp_modules.csv", "erp_erp.csv", "ERP_system.xlsx", "*erp*modules*"]
    df, p = load_any(candidates)
    if df is None:
        logging.info("No ERP modules file found.")
        return pd.DataFrame()
    df = sanitize_columns(df)
    col_mod = next((c for c in df.columns if "module" in c), df.columns[0])
    col_complex = next((c for c in df.columns if "complex" in c), None)
    cols = [col_mod] + ([col_complex] if col_complex else [])
    dim = df[cols].drop_duplicates().rename(columns={col_mod: "module_name"}).reset_index(drop=True)
    dim["erp_id"] = range(1, len(dim) + 1)
    return dim


def aggregate_ais():
    candidates = ["ais_data_cleaned.csv", "ais_data_cleaned.parquet", "*ais*"]
    df, p = load_any(candidates)
    if df is None:
        logging.info("AIS not found.")
        return pd.DataFrame()
    df = sanitize_columns(df)
    df, used = ensure_date_col(df)
    if "mmsi" not in df.columns and "mmsi_1" in df.columns:
        df = df.rename(columns={"mmsi_1": "mmsi"})
    if "sog" in df.columns:
        df["sog"] = pd.to_numeric(df["sog"], errors="coerce")
    port_col = next((c for c in df.columns if any(k in c for k in ("dest", "port", "arrival"))), None)
    if port_col:
        grouped = df.groupby(["date", port_col]).agg(
            ship_count=("mmsi", lambda s: s.nunique() if "mmsi" in df.columns else s.count()),
            avg_ship_speed=("sog", "mean"),
        ).reset_index().rename(columns={port_col: "port_name"})
    else:
        grouped = df.groupby("date").agg(
            ship_count=("mmsi", lambda s: s.nunique() if "mmsi" in df.columns else s.count()),
            avg_ship_speed=("sog", "mean")
        ).reset_index()
    grouped = grouped.loc[:, ~grouped.columns.duplicated()]
    return grouped


def aggregate_dynamic():
    candidates = ["cleaned_dynamic_supply_chain_logistics.csv", "dynamic_supply_chain_logistics_dataset.csv", "*dynamic*logistics*"]
    df, p = load_any(candidates)
    if df is None:
        logging.info(" Dynamic telemetry not found.")
        return pd.DataFrame()
    df = sanitize_columns(df)
    df, used = ensure_date_col(df)
    port_col = next((c for c in df.columns if any(k in c for k in ("port", "locode", "port_name"))), None)
    group_cols = ["date"]
    if port_col:
        group_cols.append(port_col)

    numeric_cols = []
    keywords = ["congestion", "inventory", "loading", "fuel", "cost", "delay", "lead_time", "risk", "probability", "speed"]
    for c in df.columns:
        if c in group_cols:
            continue
        non_null_count = pd.to_numeric(df[c], errors="coerce").notna().sum()
        if non_null_count > 0:
            numeric_cols.append(c)
        elif any(k in c for k in keywords):
            numeric_cols.append(c)
    numeric_cols = list(dict.fromkeys(numeric_cols))  

    if len(numeric_cols) == 0:
        logging.info(" Dynamic dataset has no numeric features to aggregate.")
        return pd.DataFrame()

    for c in numeric_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    agg = df.groupby(group_cols)[numeric_cols].mean().reset_index()
    if port_col:
        agg = agg.rename(columns={port_col: "port_name"})
    agg = agg.loc[:, ~agg.columns.duplicated()]
    return agg


def aggregate_cyber():
    candidates = ["cleaned_supply_chain_attacks.csv", "*supply_chain*attack*"]
    df, p = load_any(candidates)
    if df is None:
        logging.info(" Cyber events not found.")
        return pd.DataFrame()
    df = sanitize_columns(df)
    df, used = ensure_date_col(df)
    if "date" not in df.columns:
        return pd.DataFrame()
    region_col = next((c for c in df.columns if any(k in c for k in ("region", "country", "location"))), None)
    if region_col:
        agg = df.groupby(["date", region_col]).size().reset_index(name="cyber_attack_count").rename(columns={region_col: "region"})
    else:
        agg = df.groupby("date").size().reset_index(name="cyber_attack_count")
    return agg


def aggregate_covid():
    candidates = ["cleaned_covid_timeseries.csv", "cleaned_country_wise_latest.csv", "covid_19_clean_complete.csv", "day_wise.csv"]
    df, p = load_any(candidates)
    if df is None:
        logging.info(" Covid dataset not found.")
        return pd.DataFrame()
    df = sanitize_columns(df)
    if "date" not in df.columns:
        df, used = ensure_date_col(df)
    country_col = next((c for c in df.columns if "country" in c), None)
    if country_col and ("new_cases" in df.columns or "confirmed" in df.columns):
        if "new_cases" in df.columns:
            out = df.groupby(["date", country_col])["new_cases"].sum().reset_index().rename(columns={"new_cases": "covid_new_cases", country_col: "country"})
        else:
            out = df.groupby(["date", country_col])["confirmed"].sum().reset_index().rename(columns={"confirmed": "covid_cases", country_col: "country"})
        return out
    else:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if numeric_cols:
            out = df.groupby("date")[numeric_cols].sum().reset_index()
            return out
    return pd.DataFrame()


def aggregate_trade():
    candidates = ["cleaned_trade_exports.csv", "trade_exports.csv", "*trade*exports*"]
    df, p = load_any(candidates)
    if df is None:
        logging.info(" Trade exports not found.")
        return pd.DataFrame()
    df = sanitize_columns(df)
    if "date" not in df.columns:
        df, used = ensure_date_col(df)
    country_col = next((c for c in df.columns if "country" in c), None)
    value_col = next((c for c in df.columns if any(k in c for k in ("value", "measure", "usd"))), None)
    if country_col and value_col:
        agg = df.groupby(["date", country_col])[value_col].sum().reset_index().rename(columns={value_col: "trade_value", country_col: "country"})
    elif value_col:
        agg = df.groupby("date")[value_col].sum().reset_index().rename(columns={value_col: "trade_value"})
    else:
        agg = df.groupby("date").size().reset_index(name="trade_count")
    return agg


def build_fact_table(dim_country, dim_ports, dim_ships, dim_storms):
    logging.info("Aggregating feature datasets for fact...")

    ais = aggregate_ais()
    dynamic = aggregate_dynamic()
    cyber = aggregate_cyber()
    covid = aggregate_covid()
    trade = aggregate_trade()

    rows = []
    if ais is not None and not ais.empty:
        rows.append(ais[["date","port_name"]] if "port_name" in ais.columns else ais[["date"]])
    if dynamic is not None and not dynamic.empty:
        rows.append(dynamic[["date","port_name"]] if "port_name" in dynamic.columns else dynamic[["date"]])

    base = pd.concat(rows, ignore_index=True).drop_duplicates().reset_index(drop=True)

    fact = base.copy()

    if "port_name" in fact.columns:
        fact["port_name"] = fact["port_name"].astype(str)
    if not dim_ports.empty and "port_name" in dim_ports.columns:
        dim_ports["port_name"] = dim_ports["port_name"].astype(str)

    if ais is not None and not ais.empty:
        if "port_name" in ais.columns:
            fact = fact.merge(ais, on=["date","port_name"], how="left")
        else:
            fact = fact.merge(ais, on="date", how="left")

    if dynamic is not None and not dynamic.empty:
        if "port_name" in dynamic.columns:
            fact = fact.merge(dynamic, on=["date","port_name"], how="left")
        else:
            fact = fact.merge(dynamic, on="date", how="left")
    
    return fact

def main():
    try:
        logging.info(" Building star schema...")

        dim_country = build_dim_country()
        safe_save(dim_country, "dim_country")

        dim_ports = build_dim_ports()
        safe_save(dim_ports, "dim_ports")

        dim_ships = build_dim_ships()
        safe_save(dim_ships, "dim_ships")

        dim_storms = build_dim_storms()
        safe_save(dim_storms, "dim_storms")

        dim_cyber = build_dim_cyber()
        safe_save(dim_cyber, "dim_cyber")

        dim_erp = build_dim_erp()
        safe_save(dim_erp, "dim_erp")

        fact = build_fact_table(dim_country, dim_ports, dim_ships, dim_storms)
        safe_save(fact, "fact_supplychain_risks")

        logging.info(" Done. Star schema files and DB are in: %s", STAR_PATH)
        logging.info("Open the SQLite DB with DB Browser for SQLite or query with pandas (read_sql).")
    except Exception as e:
        logging.error("Fatal error while building star schema:\n%s", traceback.format_exc())
    finally:
        try:
            conn.close()
        except:
            pass


if __name__ == "__main__":
    main()
