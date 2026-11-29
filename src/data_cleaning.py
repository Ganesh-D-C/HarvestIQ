
import pandas as pd
from pathlib import Path


def clean_crop_data():

    # Project paths
    BASE_DIR = Path(__file__).resolve().parent.parent

    raw_file = BASE_DIR / "data" / "raw" / "district_apy.csv"
    output_dir = BASE_DIR / "data" / "processed"
    output_file = output_dir / "cleaned_crop_data.csv"

    output_dir.mkdir(parents=True, exist_ok=True)

    # Load original dataset
    df = pd.read_csv(raw_file)

    print("\n========== HARVESTIQ DATA CLEANING ==========")
    print("Original records:", len(df))

    # Remove duplicate records
    before = len(df)
    df = df.drop_duplicates()
    print("Duplicates removed:", before - len(df))

    # Remove rows with missing essential values
    before = len(df)
    df = df.dropna(
        subset=[
            "State",
            "District",
            "Year",
            "Crop",
            "Season",
            "Area",
            "Production",
            "Yield"
        ]
    )
    print("Incomplete records removed:", before - len(df))

    # Remove invalid or unknown years
    before = len(df)
    df["Year"] = df["Year"].astype(str).str.strip()
    df = df[df["Year"] != "0"]
    print("Invalid-year records removed:", before - len(df))

    # Remove aggregate Total season to prevent seasonal overlap
    before = len(df)
    df = df[df["Season"].str.strip().str.lower() != "total"]
    print("Total-season records removed:", before - len(df))

    # Keep only valid positive area and non-negative production/yield
    before = len(df)
    df = df[
        (df["Area"] > 0) &
        (df["Production"] >= 0) &
        (df["Yield"] >= 0)
    ]
    print("Invalid numeric records removed:", before - len(df))

    # Convert year range into starting year
    df["Year"] = df["Year"].str.extract(r"(\d{4})")[0]
    df = df.dropna(subset=["Year"])
    df["Year"] = df["Year"].astype(int)

    # Remove identifier columns
    df = df.drop(columns=["ID", "Sno"], errors="ignore")

    # Standardize text fields
    for column in ["State", "District", "Crop", "Season"]:
        df[column] = df[column].astype(str).str.strip()

    # Save cleaned dataset
    df.to_csv(output_file, index=False)

    print("\n========== CLEANING SUMMARY ==========")
    print("Final records:", len(df))
    print("Available crops:", df["Crop"].nunique())
    print("Available states:", df["State"].nunique())
    print("Available districts:", df["District"].nunique())
    print("Available seasons:", df["Season"].nunique())
    print("Year range:", df["Year"].min(), "-", df["Year"].max())
    print("\nSaved cleaned dataset:", output_file)

    print("\nTop 10 crops by record count:")
    print(df["Crop"].value_counts().head(10))

    return df


if __name__ == "__main__":
    clean_crop_data()
