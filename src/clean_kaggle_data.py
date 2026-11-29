import pandas as pd
from pathlib import Path

source = Path("data/raw/india_agriculture_crop_production_kaggle.csv")
output = Path("data/processed/cleaned_kaggle_crop_data.csv")

df = pd.read_csv(source)
original_rows = len(df)

required = [
    "State", "District", "Crop", "Year",
    "Season", "Area", "Yield",
    "Area Units", "Production Units"
]

# Remove rows missing essential fields
missing_rows = df[required].isna().any(axis=1).sum()
df = df.dropna(subset=required).copy()

# Clean text columns
text_columns = [
    "State", "District", "Crop", "Year",
    "Season", "Area Units", "Production Units"
]

for col in text_columns:
    df[col] = df[col].astype(str).str.strip()

# Convert numeric columns
for col in ["Area", "Production", "Yield"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Remove invalid essential numeric values
df = df.dropna(subset=["Area", "Yield"])
df = df[(df["Area"] > 0) & (df["Yield"] >= 0)].copy()

# Preserve original year label and create numeric year
df["Year_Label"] = df["Year"]
df["Year"] = df["Year"].str[:4].astype(int)

# Check duplicate records using the natural key
keys = ["State", "District", "Crop", "Year", "Season"]
key_duplicates = df.duplicated(subset=keys).sum()

output.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(output, index=False)

print("CLEANING COMPLETED")
print("Original records:", original_rows)
print("Rows missing essential fields:", missing_rows)
print("Final records:", len(df))
print("Rows removed:", original_rows - len(df))
print("Duplicate natural keys:", key_duplicates)
print("Missing Production retained:", df["Production"].isna().sum())
print("Zero Yield retained:", (df["Yield"] == 0).sum())
print("Year range:", df["Year"].min(), "to", df["Year"].max())
print("States:", df["State"].nunique())
print("Districts:", df["District"].nunique())
print("Crops:", df["Crop"].nunique())
print("Output:", output)
