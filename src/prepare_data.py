
from pathlib import Path
import pandas as pd

# =====================================
# 1. Paths and configuration
# =====================================

DATA_DIR = Path("data")
RESULTS_DIR = Path("results")

RESULTS_DIR.mkdir(exist_ok=True)

STORE = "CA_1"
TOP_N = 10

TRAIN_END = 1885
VAL_END = 1913
TEST_END = 1941

sales_path = DATA_DIR / "sales_train_evaluation.csv"
calendar_path = DATA_DIR / "calendar.csv"
prices_path = DATA_DIR / "sell_prices.csv"


# =====================================
# 2. Load sales data
# =====================================

print("Loading sales data...")

day_columns = [f"d_{i}" for i in range(1, TEST_END + 1)]

sales = pd.read_csv(
    sales_path,
    usecols=[
        "item_id",
        "dept_id",
        "cat_id",
        "store_id",
        *day_columns
    ]
)

# Keep only CA_1
sales = sales[sales["store_id"] == STORE].copy()

print("Products in CA_1:", len(sales))


# =====================================
# 3. Select top 10 products
# =====================================

print("\nSelecting top products...")

# Use training period only
sales["total_sales"] = sales[
    [f"d_{i}" for i in range(1, TRAIN_END + 1)]
].sum(axis=1)

top_products = (
    sales.sort_values("total_sales", ascending=False)
    .head(TOP_N)
    .copy()
)

selected_products = top_products[
    ["item_id", "dept_id", "cat_id", "store_id", "total_sales"]
]

selected_products.to_csv(
    RESULTS_DIR / "selected_products.csv",
    index=False
)

print("\nSelected products:")
print(selected_products.to_string(index=False))


# =====================================
# 4. Convert sales from wide to long
# =====================================

print("\nConverting sales to long format...")

id_columns = [
    "item_id",
    "dept_id",
    "cat_id",
    "store_id"
]

daily_sales = top_products[
    id_columns + day_columns
].melt(
    id_vars=id_columns,
    var_name="d",
    value_name="demand"
)

daily_sales["day_num"] = (
    daily_sales["d"].str.replace("d_", "", regex=False)
    .astype(int)
)


# =====================================
# 5. Load and merge calendar
# =====================================

print("\nMerging calendar...")

calendar = pd.read_csv(calendar_path)

daily_sales = daily_sales.merge(
    calendar,
    on="d",
    how="left",
    validate="many_to_one"
)

daily_sales["date"] = pd.to_datetime(
    daily_sales["date"]
)


# =====================================
# 6. Merge weekly prices
# =====================================

print("\nMerging prices...")

prices = pd.read_csv(prices_path)

daily_sales = daily_sales.merge(
    prices,
    on=["store_id", "item_id", "wm_yr_wk"],
    how="left",
    validate="many_to_one"
)


# =====================================
# 7. Define chronological splits
# =====================================

def assign_split(day):

    if day <= TRAIN_END:
        return "train"

    elif day <= VAL_END:
        return "validation"

    else:
        return "test"


daily_sales["split"] = daily_sales["day_num"].apply(
    assign_split
)

daily_sales = daily_sales.sort_values(
    ["item_id", "day_num"]
).reset_index(drop=True)


# =====================================
# 8. Save processed dataset
# =====================================

output_path = RESULTS_DIR / "daily_demand_CA1_top10.csv"

daily_sales.to_csv(
    output_path,
    index=False
)


# =====================================
# 9. Final report
# =====================================

print("\n========== FINAL REPORT ==========")

print("Number of products:", daily_sales["item_id"].nunique())

print("Number of observations:", len(daily_sales))

print("\nSplit distribution:")
print(daily_sales["split"].value_counts())

print("\nMissing values:")
print(
    daily_sales[
        ["demand", "sell_price", "date"]
    ].isnull().sum()
)

print("\nFirst 10 observations:")
print(
    daily_sales[
        [
            "item_id",
            "date",
            "demand",
            "sell_price",
            "split"
        ]
    ].head(10)
)

print("\nSaved:", output_path)
print("DATA PREPARATION COMPLETED!")
