from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error
)

# =====================================
# 1. Configuration
# =====================================

INPUT_PATH = Path("results/modeling_features.csv")

OUTPUT_DIR = Path("results/final_evaluation")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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
    "rolling_std_7"
]

FEATURES = NUMERIC_FEATURES + ["item_id"]

TARGET = "demand"

# =====================================
# 2. Load data
# =====================================

df = pd.read_csv(INPUT_PATH)

train_val = df[
    df["split"].isin(["train", "validation"])
].copy()

test = df[
    df["split"] == "test"
].copy()

X_train = train_val[FEATURES]
y_train = train_val[TARGET]

X_test = test[FEATURES]
y_test = test[TARGET]

print("Training + Validation:", len(train_val))
print("Test:", len(test))

# =====================================
# 3. Preprocessing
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
            ["item_id"]
        )
    ]
)

# =====================================
# 4. Train final Random Forest
# =====================================

print("\nTraining final Random Forest...")

model = Pipeline(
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

model.fit(X_train, y_train)

# =====================================
# 5. Predictions
# =====================================

rf_predictions = np.maximum(
    model.predict(X_test),
    0
)

naive_predictions = np.maximum(
    X_test["lag_7"].to_numpy(),
    0
)

# =====================================
# 6. Evaluation
# =====================================

def calculate_metrics(actual, predicted):

    mae = mean_absolute_error(
        actual,
        predicted
    )

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    wape = (
        np.abs(actual - predicted).sum()
        / np.abs(actual).sum()
    ) * 100

    return {
        "MAE": mae,
        "RMSE": rmse,
        "WAPE": wape
    }


results = pd.DataFrame([
    {
        "Model": "Random Forest",
        **calculate_metrics(
            y_test.to_numpy(),
            rf_predictions
        )
    },
    {
        "Model": "Seasonal Naive",
        **calculate_metrics(
            y_test.to_numpy(),
            naive_predictions
        )
    }
])

print("\n========== FINAL TEST RESULTS ==========")

print(results.round(3).to_string(index=False))

# =====================================
# 7. Save predictions
# =====================================

predictions = test[
    ["item_id", "date", "demand"]
].copy()

predictions["Random_Forest"] = rf_predictions

predictions["Seasonal_Naive"] = naive_predictions

predictions.to_csv(
    OUTPUT_DIR / "test_predictions.csv",
    index=False
)

results.to_csv(
    OUTPUT_DIR / "test_metrics.csv",
    index=False
)

print("\nResults saved in:", OUTPUT_DIR)

print("\nTEST EVALUATION COMPLETED!")