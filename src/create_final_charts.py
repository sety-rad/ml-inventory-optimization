
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# =====================================
# 1. Paths
# =====================================

INPUT_PATH = Path(
    "results/inventory/inventory_results.csv"
)

OUTPUT_DIR = Path(
    "results/final_charts"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# =====================================
# 2. Load results
# =====================================

df = pd.read_csv(INPUT_PATH)

df = df.sort_values(
    ["Cost_Ratio", "Policy"]
)

ratios = sorted(
    df["Cost_Ratio"].unique()
)

policies = [
    "Traditional",
    "Traditional Cost-Aware",
    "ML Point Forecast",
    "ML Cost-Aware"
]


# =====================================
# 3. Chart 1: Total Cost
# =====================================

pivot_cost = df.pivot(
    index="Cost_Ratio",
    columns="Policy",
    values="Total_Cost"
)

pivot_cost = pivot_cost[policies]

ax = pivot_cost.plot(
    kind="bar",
    figsize=(12, 6)
)

ax.set_title(
    "Inventory Cost Comparison"
)

ax.set_xlabel(
    "Shortage Cost / Holding Cost (b/h)"
)

ax.set_ylabel(
    "Total Inventory Cost"
)

ax.legend(
    title="Policy"
)

ax.grid(
    axis="y",
    alpha=0.3
)

plt.xticks(rotation=0)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "total_cost_comparison.png",
    dpi=300
)

plt.close()


# =====================================
# 4. Chart 2: Cost vs Fill Rate
# =====================================

fig, axes = plt.subplots(
    2,
    2,
    figsize=(13, 9)
)

axes = axes.flatten()

for i, ratio in enumerate(ratios):

    subset = df[
        df["Cost_Ratio"] == ratio
    ]

    ax = axes[i]

    for policy in policies:

        row = subset[
            subset["Policy"] == policy
        ]

        if row.empty:
            continue

        fill_rate = row["Fill_Rate"].iloc[0]
        total_cost = row["Total_Cost"].iloc[0]

        ax.scatter(
            fill_rate,
            total_cost,
            s=90
        )

        ax.annotate(
            policy,
            (
                fill_rate,
                total_cost
            ),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8
        )

    ax.set_title(
        f"Shortage/Holding Cost Ratio = {ratio}"
    )

    ax.set_xlabel(
        "Fill Rate (%)"
    )

    ax.set_ylabel(
        "Total Inventory Cost"
    )

    ax.grid(
        alpha=0.3
    )

plt.suptitle(
    "Inventory Cost vs Service Level",
    fontsize=15
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "cost_vs_fill_rate.png",
    dpi=300
)

plt.close()


# =====================================
# 5. Chart 3: Leftover vs Shortage
# =====================================

fig, axes = plt.subplots(
    2,
    2,
    figsize=(13, 9)
)

axes = axes.flatten()

for i, ratio in enumerate(ratios):

    subset = df[
        df["Cost_Ratio"] == ratio
    ]

    ax = axes[i]

    for policy in policies:

        row = subset[
            subset["Policy"] == policy
        ]

        if row.empty:
            continue

        leftover = row[
            "Average_Leftover"
        ].iloc[0]

        shortage = row[
            "Average_Shortage"
        ].iloc[0]

        ax.scatter(
            leftover,
            shortage,
            s=90
        )

        ax.annotate(
            policy,
            (
                leftover,
                shortage
            ),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8
        )

    ax.set_title(
        f"Cost Ratio = {ratio}"
    )

    ax.set_xlabel(
        "Average Leftover"
    )

    ax.set_ylabel(
        "Average Shortage"
    )

    ax.grid(
        alpha=0.3
    )

plt.suptitle(
    "Inventory Trade-off: Leftover vs Shortage",
    fontsize=15
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "leftover_vs_shortage.png",
    dpi=300
)

plt.close()


# =====================================
# 6. Summary
# =====================================

print("\nFINAL CHARTS CREATED!")

print(
    "Output directory:",
    OUTPUT_DIR
)

print("\nCreated files:")

for path in OUTPUT_DIR.glob("*.png"):
    print(path)
