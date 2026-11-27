
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


# =====================================
# 1. Configuration
# =====================================

INPUT_PATH = Path("results/modeling_features.csv")
OUTPUT_DIR = Path("results/modeling")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "demand"

NUMERIC_FEATURES = [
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
    "rolling_std_7",
]

CATEGORICAL_FEATURES = ["item_id"]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


# =====================================
# 2. Load dataset
# =====================================

print("Loading modeling dataset...")

df = pd.read_csv(INPUT_PATH)

train = df[df["split"] == "train"].copy()
validation = df[df["split"] == "validation"].copy()

X_train = train[FEATURES]
y_train = train[TARGET]

X_val = validation[FEATURES]
y_val = validation[TARGET]

print("Training observations:", len(train))
print("Validation observations:", len(validation))


# =====================================
# 3. Evaluation function
# =====================================

def evaluate_model(y_true, predictions):

    predictions = np.maximum(predictions, 0)

    mae = mean_absolute_error(y_true, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_true, predictions)
    )

    wape = (
        np.abs(y_true - predictions).sum()
        / np.abs(y_true).sum()
    ) * 100

    return {
        "MAE": mae,
        "RMSE": rmse,
        "WAPE": wape
    }


results = []
validation_predictions = validation[
    ["item_id", "date", "demand"]
].copy()


# =====================================
# 4. Seasonal Naive Baseline
# =====================================

print("\nTraining Seasonal Naive Baseline...")

baseline_predictions = X_val["lag_7"].to_numpy()

baseline_metrics = evaluate_model(
    y_val.to_numpy(),
    baseline_predictions
)

results.append({
    "Model": "Seasonal Naive",
    **baseline_metrics
})

validation_predictions["Seasonal_Naive"] = np.maximum(
    baseline_predictions, 0
)


# =====================================
# 5. Preprocessing
# =====================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            SimpleImputer(strategy="median"),
            NUMERIC_FEATURES
        ),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            CATEGORICAL_FEATURES
        )
    ]
)


# =====================================
# 6. Linear Regression
# =====================================

print("\nTraining Linear Regression...")

linear_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", LinearRegression())
    ]
)

linear_model.fit(X_train, y_train)

linear_predictions = linear_model.predict(X_val)

linear_predictions = np.maximum(
    linear_predictions, 0
)

linear_metrics = evaluate_model(
    y_val.to_numpy(),
    linear_predictions
)

results.append({
    "Model": "Linear Regression",
    **linear_metrics
})

validation_predictions["Linear_Regression"] = linear_predictions


# =====================================
# 7. Random Forest
# =====================================

print("\nTraining Random Forest...")

rf_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "model",
            RandomForestRegressor(
                n_estimators=300,
                max_depth=15,
                min_samples_leaf=5,
                random_state=42,
                n_jobs=-1
            )
        )
    ]
)

rf_model.fit(X_train, y_train)

rf_predictions = rf_model.predict(X_val)

rf_predictions = np.maximum(
    rf_predictions, 0
)

rf_metrics = evaluate_model(
    y_val.to_numpy(),
    rf_predictions
)

results.append({
    "Model": "Random Forest",
    **rf_metrics
})

validation_predictions["Random_Forest"] = rf_predictions


# =====================================
# 8. Compare results
# =====================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "WAPE"
).reset_index(drop=True)

print("\n========== VALIDATION RESULTS ==========")

print(results_df.round(3).to_string(index=False))

results_df.to_csv(
    OUTPUT_DIR / "validation_metrics.csv",
    index=False
)

validation_predictions.to_csv(
    OUTPUT_DIR / "validation_predictions.csv",
    index=False
)


# =====================================
# 9. Plot model comparison
# =====================================

plt.figure(figsize=(9, 5))

plt.bar(
    results_df["Model"],
    results_df["WAPE"]
)

plt.title("Model Comparison - Validation WAPE")
plt.xlabel("Model")
plt.ylabel("WAPE (%)")
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "model_comparison.png",
    dpi=150
)

plt.show()


# =====================================
# 10. Actual vs predicted
# =====================================

sample_product = "FOODS_3_090"

sample = validation_predictions[
    validation_predictions["item_id"] == sample_product
].copy()

sample["date"] = pd.to_datetime(sample["date"])

plt.figure(figsize=(13, 5))

plt.plot(
    sample["date"],
    sample["demand"],
    label="Actual",
    marker="o"
)

plt.plot(
    sample["date"],
    sample["Seasonal_Naive"],
    label="Seasonal Naive",
    linestyle="--"
)

plt.plot(
    sample["date"],
    sample["Linear_Regression"],
    label="Linear Regression"
)

plt.plot(
    sample["date"],
    sample["Random_Forest"],
    label="Random Forest"
)

plt.title(f"Actual vs Predicted Demand - {sample_product}")
plt.xlabel("Date")
plt.ylabel("Units Sold")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "actual_vs_predicted.png",
    dpi=150
)

plt.show()


print("\nMODELING COMPLETED SUCCESSFULLY!")
print("Results saved in:", OUTPUT_DIR)
