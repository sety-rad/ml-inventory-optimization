
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# =====================================
# 1. Load processed dataset
# =====================================

DATA_PATH = Path("results/daily_demand_CA1_top10.csv")
RESULTS_DIR = Path("results/eda")

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH, parse_dates=["date"])

print("========== DATA OVERVIEW ==========")

print("Shape:", df.shape)
print("Products:", df["item_id"].nunique())
print("Date range:", df["date"].min(), "to", df["date"].max())


# =====================================
# 2. Descriptive statistics
# =====================================

print("\n========== DEMAND STATISTICS ==========")

print(
    df.groupby("item_id")["demand"]
    .agg(["mean", "std", "min", "max", "sum"])
    .round(2)
)

# =====================================
# 3. Missing price analysis
# =====================================

print("\n========== MISSING PRICE ANALYSIS ==========")

missing_prices = df[df["sell_price"].isna()]

print("Total missing prices:", len(missing_prices))

print("\nMissing prices by product:")

print(
    missing_prices.groupby("item_id")
    .size()
    .sort_values(ascending=False)
)

print("\nMissing price date range:")

print(
    missing_prices.groupby("item_id")["date"]
    .agg(["min", "max"])
)


# =====================================
# 4. Plot daily demand
# =====================================

plt.figure(figsize=(15, 6))

for item in df["item_id"].unique():

    product_data = df[df["item_id"] == item]

    plt.plot(
        product_data["date"],
        product_data["demand"],
        label=item,
        alpha=0.7
    )

plt.title("Daily Demand of Top 10 Products - CA_1")
plt.xlabel("Date")
plt.ylabel("Units Sold")
plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(RESULTS_DIR / "daily_demand.png", dpi=150)
plt.show()


# =====================================
# 5. Average demand by weekday
# =====================================

df["weekday"] = df["date"].dt.day_name()

weekday_order = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday"
]

weekday_demand = (
    df.groupby("weekday")["demand"]
    .mean()
    .reindex(weekday_order)
)

plt.figure(figsize=(10, 5))

weekday_demand.plot(kind="bar")

plt.title("Average Demand by Day of Week")
plt.xlabel("Day")
plt.ylabel("Average Daily Demand")
plt.xticks(rotation=30)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(RESULTS_DIR / "weekday_demand.png", dpi=150)
plt.show()


# =====================================
# 6. Average demand by product
# =====================================

product_demand = (
    df.groupby("item_id")["demand"]
    .mean()
    .sort_values(ascending=False)
)

plt.figure(figsize=(12, 5))

product_demand.plot(kind="bar")

plt.title("Average Daily Demand by Product")
plt.xlabel("Product")
plt.ylabel("Average Daily Demand")
plt.xticks(rotation=45)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(RESULTS_DIR / "product_demand.png", dpi=150)
plt.show()


# =====================================
# 7. Promotion analysis
# =====================================

if "event_name_1" in df.columns:

    df["has_event"] = df["event_name_1"].notna()

    event_comparison = (
        df.groupby("has_event")["demand"]
        .mean()
    )

    print("\n========== EVENT ANALYSIS ==========")
    print(event_comparison)


print("\nEDA COMPLETED SUCCESSFULLY!")
print("Plots saved in:", RESULTS_DIR)
