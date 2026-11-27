
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =====================================
# 1. Configuration
# =====================================

BASE_DIR = Path("results")

VALIDATION_PATH = (
    BASE_DIR / "modeling" / "validation_predictions.csv"
)

TEST_PATH = (
    BASE_DIR / "final_evaluation" / "test_predictions.csv"
)

FEATURES_PATH = (
    BASE_DIR / "modeling_features.csv"
)

OUTPUT_DIR = BASE_DIR / "inventory"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

HOLDING_COST = 1.0

SHORTAGE_COST_RATIOS = [1, 2, 5, 10]


# =====================================
# 2. Load validation predictions
# =====================================

print("Loading validation predictions...")

validation = pd.read_csv(
    VALIDATION_PATH,
    parse_dates=["date"]
)

features = pd.read_csv(
    FEATURES_PATH,
    parse_dates=["date"]
)

validation_features = features[
    features["split"] == "validation"
][
    [
        "item_id",
        "date",
        "rolling_mean_7"
    ]
]

validation = validation.merge(
    validation_features,
    on=["item_id", "date"],
    how="left"
)

# =====================================
# 3. Calculate validation residuals
# =====================================

validation["rf_residual"] = (
    validation["demand"]
    - validation["Random_Forest"]
)

validation["traditional_residual"] = (
    validation["demand"]
    - validation["rolling_mean_7"]
)

print("Validation rows:", len(validation))


# =====================================
# 4. Load test predictions
# =====================================

print("\nLoading test predictions...")

test = pd.read_csv(
    TEST_PATH,
    parse_dates=["date"]
)

test_features = features[
    features["split"] == "test"
][
    [
        "item_id",
        "date",
        "rolling_mean_7"
    ]
]

test = test.merge(
    test_features,
    on=["item_id", "date"],
    how="left"
)

print("Test rows:", len(test))


# =====================================
# 5. Inventory cost function
# =====================================

def calculate_cost(
    order_quantity,
    actual_demand,
    holding_cost,
    shortage_cost
):

    leftover = np.maximum(
        order_quantity - actual_demand,
        0
    )

    shortage = np.maximum(
        actual_demand - order_quantity,
        0
    )

    total_cost = (
        holding_cost * leftover
        + shortage_cost * shortage
    )

    return total_cost, leftover, shortage


# =====================================
# 6. Evaluation function
# =====================================

def evaluate_policy(
    data,
    order_column,
    policy_name,
    shortage_cost
):

    actual = data["demand"].to_numpy()

    order = np.maximum(
        data[order_column].to_numpy(),
        0
    )

    total_cost, leftover, shortage = calculate_cost(
        order,
        actual,
        HOLDING_COST,
        shortage_cost
    )

    total_demand = actual.sum()

    summary = {
        "Policy": policy_name,
        "Shortage_Cost": shortage_cost,
        "Total_Cost": total_cost.sum(),
        "Average_Cost": total_cost.mean(),
        "Stockout_Rate": (shortage > 0).mean() * 100,
        "Average_Leftover": leftover.mean(),
        "Average_Shortage": shortage.mean(),
        "Fill_Rate": (
            1 - shortage.sum() / total_demand
        ) * 100
    }

    return summary


# =====================================
# 7. Run inventory experiments
# =====================================

all_results = []
all_decisions = []

print("\nRunning inventory experiments...")

for ratio in SHORTAGE_COST_RATIOS:

    shortage_cost = (
        HOLDING_COST * ratio
    )

    alpha = (
        shortage_cost
        / (shortage_cost + HOLDING_COST)
    )

    print(
        f"\nShortage/Holding ratio: {ratio}"
    )

    # ---------------------------------
    # Calculate residual quantiles
    # ---------------------------------

    rf_quantiles = (
        validation.groupby("item_id")["rf_residual"]
        .quantile(alpha)
    )

    traditional_quantiles = (
        validation.groupby("item_id")[
            "traditional_residual"
        ]
        .quantile(alpha)
    )

    # ---------------------------------
    # Create order quantities
    # ---------------------------------

    data = test.copy()

    data["Traditional"] = (
        data["rolling_mean_7"]
    )

    data["ML_Point_Forecast"] = (
        data["Random_Forest"]
    )

    data["Traditional_Cost_Aware"] = (
        data["rolling_mean_7"]
        + data["item_id"].map(
            traditional_quantiles
        )
    )

    data["ML_Cost_Aware"] = (
        data["Random_Forest"]
        + data["item_id"].map(
            rf_quantiles
        )
    )

    # ---------------------------------
    # Evaluate policies
    # ---------------------------------

    policies = [
        ("Traditional", "Traditional"),
        (
            "ML Point Forecast",
            "ML_Point_Forecast"
        ),
        (
            "Traditional Cost-Aware",
            "Traditional_Cost_Aware"
        ),
        (
            "ML Cost-Aware",
            "ML_Cost_Aware"
        )
    ]

    for policy_name, order_column in policies:

        result = evaluate_policy(
            data,
            order_column,
            policy_name,
            shortage_cost
        )

        result["Cost_Ratio"] = ratio
        result["Quantile"] = alpha

        all_results.append(result)

    # ---------------------------------
    # Save daily decisions
    # ---------------------------------

    data["Cost_Ratio"] = ratio

    all_decisions.append(
        data[
            [
                "item_id",
                "date",
                "demand",
                "Cost_Ratio",
                "Traditional",
                "ML_Point_Forecast",
                "Traditional_Cost_Aware",
                "ML_Cost_Aware"
            ]
        ].copy()
    )


# =====================================
# 8. Save results
# =====================================

results_df = pd.DataFrame(all_results)

results_df = results_df.sort_values(
    ["Cost_Ratio", "Total_Cost"]
)

decisions_df = pd.concat(
    all_decisions,
    ignore_index=True
)

results_df.to_csv(
    OUTPUT_DIR / "inventory_results.csv",
    index=False
)

decisions_df.to_csv(
    OUTPUT_DIR / "inventory_decisions.csv",
    index=False
)


# =====================================
# 9. Print summary
# =====================================

print("\n========== INVENTORY RESULTS ==========")

print(
    results_df[
        [
            "Cost_Ratio",
            "Policy",
            "Total_Cost",
            "Average_Cost",
            "Stockout_Rate",
            "Fill_Rate"
        ]
    ].round(3).to_string(index=False)
)


# =====================================
# 10. Plot total cost comparison
# =====================================

for ratio in SHORTAGE_COST_RATIOS:

    subset = results_df[
        results_df["Cost_Ratio"] == ratio
    ]

    plt.figure(figsize=(10, 5))

    plt.bar(
        subset["Policy"],
        subset["Total_Cost"]
    )

    plt.title(
        f"Inventory Cost Comparison (b/h = {ratio})"
    )

    plt.xlabel("Policy")
    plt.ylabel("Total Inventory Cost")

    plt.xticks(rotation=25)

    plt.grid(
        axis="y",
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR
        / f"cost_comparison_ratio_{ratio}.png",
        dpi=150
    )

    plt.close()


print("\nINVENTORY OPTIMIZATION COMPLETED!")
print("Results saved in:", OUTPUT_DIR)
