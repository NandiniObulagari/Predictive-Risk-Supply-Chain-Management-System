import pandas as pd
import glob, os

DATA_PATH = r"C:\Users\Chetana\OneDrive\Desktop\SCM\DATA"
OUT_FILE = os.path.join(DATA_PATH, "merged_2023_March_01_07.csv")

# 1️⃣ Get only files from 2023-03-01 to 2023-03-07
files = []
for day in range(1, 8):
    filename = os.path.join(DATA_PATH, f"2023-03-{day:02d}.csv")
    if os.path.exists(filename):
        files.append(filename)

print(f"✅ Found {len(files)} files for March 1–7.")

dfs = []
for f in files:
    try:
        df = pd.read_csv(f, encoding='utf-8', on_bad_lines='skip')
        df["source_file"] = os.path.basename(f)
        dfs.append(df)
        print(f"✅ Loaded {f} | rows={len(df)}")
    except Exception as e:
        print(f"❌ Failed to load {f}: {e}")

# 2️⃣ Merge
if dfs:
    combined = pd.concat(dfs, ignore_index=True)
    combined.to_csv(OUT_FILE, index=False)
    print(f"✅ Merged CSV saved: {OUT_FILE}")
    print(f"🔢 Shape: {combined.shape}")
else:
    print("⚠️ No files loaded — check file names / path")
