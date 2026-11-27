
from pathlib import Path
import pandas as pd

# Project paths
DATA_DIR = Path("data")

sales_path = DATA_DIR / "sales_train_evaluation.csv"
calendar_path = DATA_DIR / "calendar.csv"
prices_path = DATA_DIR / "sell_prices.csv"

# Check files
files = [sales_path, calendar_path, prices_path]

print("========== FILE CHECK ==========")

for file in files:
    if file.exists():
        size_mb = file.stat().st_size / (1024 ** 2)
        print(f"{file.name}: {size_mb:.2f} MB")
    else:
        print(f"ERROR: {file.name} NOT FOUND")

# Inspect sales data
print("\n========== SALES DATA ==========")

sales = pd.read_csv(
    sales_path,
    usecols=["item_id", "dept_id", "cat_id", "store_id", "state_id"]
)

print("Number of product-store rows:", len(sales))
print("Number of unique products:", sales["item_id"].nunique())
print("Stores:", sorted(sales["store_id"].unique()))
print("Categories:", sorted(sales["cat_id"].unique()))

# Inspect calendar
print("\n========== CALENDAR DATA ==========")

calendar = pd.read_csv(calendar_path)

print("Calendar shape:", calendar.shape)
print("\nCalendar columns:")
print(calendar.columns.tolist())

print("\nFirst 5 calendar rows:")
print(calendar.head())

# Inspect price file without loading it all
print("\n========== PRICE DATA ==========")

prices_header = pd.read_csv(prices_path, nrows=0)

print("Price columns:")
print(prices_header.columns.tolist())

print("\nDATA INSPECTION COMPLETED!")
