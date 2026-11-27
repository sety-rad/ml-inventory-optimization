
from pathlib import Path
import pandas as pd

# =====================================
# 1. Configuration
# =====================================

INPUT_PATH = Path("results/daily_demand_CA1_top10.csv")
OUTPUT_PATH = Path("results/modeling_features.csv")

# =====================================
# 2. Load data
# =====================================

print("Loading dataset...")

df = pd.read_csv(
    INPUT_PATH,
    parse_dates=["date"]
)

df = df.sort_values(
    ["item_id", "day_num"]
).reset_index(drop=True)

print("Original observations:", len(df))

# =====================================
# 3. Handle pre-launch period
# =====================================

print("\nRemoving pre-launch observations...")

missing_price_rows = (
    (df["item_id"] == "FOODS_3_120")
    & (df["sell_price"].isna())
)

print("Pre-launch observations:", missing_price_rows.sum())

df = df.loc[~missing_price_rows].copy()

print("Observations after cleaning:", len(df))

# Check remaining missing prices
print("Remaining missing prices:", df["sell_price"].isna().sum())

# =====================================
# 4. Time-based features
# =====================================

print("\nCreating time features...")

df["day_of_week"] = df["date"].dt.dayofweek

df["month"] = df["date"].dt.month

df["is_weekend"] = (
    df["day_of_week"] >= 5
).astype(int)

# Calendar event indicator
df["has_event"] = (
    df["event_name_1"].notna()
    | df["event_name_2"].notna()
).astype(int)

# California SNAP indicator
df["snap_CA"] = df["snap_CA"].fillna(0).astype(int)

# =====================================
# 5. Lag features
# =====================================

print("\nCreating lag features...")

grouped = df.groupby("item_id", sort=False)["demand"]

for lag in [1, 7, 14]:
    df[f"lag_{lag}"] = grouped.shift(lag)

# =====================================
# 6. Rolling statistics
# =====================================

print("\nCreating rolling features...")

df["rolling_mean_7"] = (
    df.groupby("item_id")["demand"]
    .transform(
        lambda s: s.shift(1).rolling(
            window=7,
            min_periods=7
        ).mean()
    )
)

df["rolling_mean_28"] = (
    df.groupby("item_id")["demand"]
    .transform(
        lambda s: s.shift(1).rolling(
            window=28,
            min_periods=28
        ).mean()
    )
)

df["rolling_std_7"] = (
    df.groupby("item_id")["demand"]
    .transform(
        lambda s: s.shift(1).rolling(
            window=7,
            min_periods=7
        ).std()
    )
)

# =====================================
# 7. Remove rows with unavailable lags
# =====================================

feature_columns = [
    "item_id",
    "day_num",
    "day_of_week",
    "month",
    "is_weekend",
    "has_event",
    "snap_CA",
    "sell_price",
    "lag_1",
    "lag_7",
    "lag_14",
    "rolling_mean_7",
    "rolling_mean_28",
    "rolling_std_7"
]

target_column = "demand"

required_columns = (
    feature_columns
    + [target_column, "split", "date"]
)

df = df.dropna(
    subset=required_columns
).copy()

# =====================================
# 8. Save modeling dataset
# =====================================

df = df.sort_values(
    ["item_id", "day_num"]
).reset_index(drop=True)

df.to_csv(
    OUTPUT_PATH,
    index=False
)

# =====================================
# 9. Report
# =====================================

print("\n========== FEATURE ENGINEERING REPORT ==========")

print("Final dataset shape:", df.shape)

print("\nNumber of products:", df["item_id"].nunique())

print("\nSplit distribution:")
print(df["split"].value_counts())

print("\nFeature columns:")
print(feature_columns)

print("\nMissing values in features:")
print(df[required_columns].isna().sum())

print("\nFirst 10 observations:")
print(
    df[
        [
            "item_id",
            "date",
            "demand",
            "lag_1",
            "lag_7",
            "rolling_mean_7",
            "sell_price"
        ]
    ].head(10)
)

print("\nSaved to:", OUTPUT_PATH)

print("\nFEATURE ENGINEERING COMPLETED!")
