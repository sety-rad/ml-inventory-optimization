# ML-Driven Inventory Optimization under Demand Uncertainty

A small research-oriented project at the intersection of **Machine Learning (ML)** and **Operations Research (OR)**.

The project combines retail demand forecasting with cost-aware inventory decisions using the M5 Walmart retail dataset.

The main objective is to investigate whether better demand forecasts, combined with inventory optimization, can reduce operational costs under different shortage-to-holding cost ratios.

## Research Question

How can machine learning-based demand forecasts improve inventory decisions when the cost of a stockout differs from the cost of holding excess inventory?

More specifically:

- Does a more accurate demand forecast lead to lower inventory costs?
- How should order quantities change when shortage costs increase?
- Can a cost-aware inventory policy outperform a point-forecast-based policy?

## Project Overview

This project follows a Predict-then-Optimize approach:

1. Prepare and explore historical retail sales data.
2. Build time-based features for demand forecasting.
3. Train and evaluate machine learning models.
4. Use forecast errors to construct cost-aware inventory policies.
5. Compare inventory costs and service levels under different cost structures.

The project focuses on a simplified single-period inventory setting.

## Dataset

This project uses the **M5 Forecasting – Accuracy** dataset, which contains historical Walmart retail sales data.

Due to the large size of the original dataset files, they are hosted externally rather than included in this repository.

### Download the Data

The three required CSV files can be downloaded from the following Zenodo links:

- [calendar.csv](https://zenodo.org/records/10203108/files/calendar.csv?download=1)
- [sales_train_evaluation.csv](https://zenodo.org/records/10203108/files/sales_train_evaluation.csv?download=1)
- [sell_prices.csv](https://zenodo.org/records/10203108/files/sell_prices.csv?download=1)

[Zenodo dataset record](https://zenodo.org/records/10203108)

### Setup Instructions

1. Download all three CSV files using the links above.
2. Create a folder named `data` in the project root directory.
3. Place all three downloaded files inside the `data/` folder.
4. Ensure that the filenames remain unchanged.
5. Run the project using the instructions in the Installation section.

The expected directory structure is:

```text
ml-inventory-optimization/
│
├── data/
│   ├── calendar.csv
│   ├── sales_train_evaluation.csv
│   └── sell_prices.csv
│
├── src/
├── results/
├── README.md
└── requirements.txt
```

### Dataset Scope

For computational simplicity, this project focuses on:

- **Store:** CA_1
- **Number of products:** 10
- **Category:** Foods
- **Demand frequency:** Daily unit sales

The ten products were selected based on their highest historical sales volume within store CA_1.

The selected data covers January 2011 to May 2016.

The original M5 dataset includes daily sales, calendar information, and product prices.

## Methodology

### 1. Data Preparation

The raw sales data is transformed into a daily product-level dataset.

The preparation pipeline includes:

- Selecting the top 10 products in store CA_1
- Converting sales data from wide to long format
- Merging calendar information
- Merging product prices
- Identifying and removing pre-launch observations

A total of 364 pre-launch observations with missing prices were identified and removed.

### 2. Exploratory Data Analysis

Exploratory analysis was performed to understand:

- Daily demand distributions
- Product-level sales patterns
- Missing price observations
- Calendar events
- Differences in demand across products

### 3. Feature Engineering

The following features were created:

| Feature | Description |
|---|---|
| `day_num` | Time index |
| `day_of_week` | Day of the week |
| `month` | Calendar month |
| `is_weekend` | Weekend indicator |
| `has_event` | Calendar event indicator |
| `snap_CA` | SNAP program indicator for California |
| `sell_price` | Product selling price |
| `lag_1` | Previous day's demand |
| `lag_7` | Demand seven days earlier |
| `lag_14` | Demand fourteen days earlier |
| `rolling_mean_7` | Previous seven-day average demand |
| `rolling_mean_28` | Previous twenty-eight-day average demand |
| `rolling_std_7` | Previous seven-day demand variability |

Rolling and lag features are constructed using historical demand.

### 4. Demand Forecasting

Three forecasting approaches were evaluated:

- Seasonal Naive
- Linear Regression
- Random Forest Regressor

The models were evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Weighted Absolute Percentage Error (WAPE)

The Random Forest model was selected based on validation performance.

### 5. Inventory Optimization

The inventory decision is based on a single-period cost function:

\[
C(q,d)=h\max(q-d,0)+b\max(d-q,0)
\]

where:

- \(q\): order quantity
- \(d\): actual demand
- \(h\): holding cost per unit
- \(b\): shortage cost per unit

The holding cost is normalized to:

\[
h=1
\]

The shortage-to-holding cost ratio is varied:

\[
b/h \in \{1,2,5,10\}
\]

This allows the experiment to investigate how inventory decisions change as stockouts become more expensive.

### 6. Inventory Policies

Four policies are compared.

**Traditional**

Order quantity based on the previous seven-day average demand.

**Traditional Cost-Aware**

The seven-day average forecast is adjusted using a residual quantile estimated from validation data.

**ML Point Forecast**

Order quantity based directly on the Random Forest demand forecast.

**ML Cost-Aware**

The Random Forest forecast is adjusted using a cost-dependent quantile of validation residuals.

The cost-aware policies use:

\[
\alpha=\frac{b}{b+h}
\]

The safety-stock adjustment is estimated from the corresponding validation residual quantile.

This approach connects demand forecasting with the economic objective of inventory management.

## Experimental Setup

The modeling dataset was divided chronologically into:

| Split | Observations |
|---|---:|
| Train | 18,206 |
| Validation | 280 |
| Test | 280 |
| Total | 18,766 |

The validation set is used for model selection and residual quantile estimation.

The test set is used for final forecasting and inventory policy evaluation.

The test period contains 28 daily observations for each of the 10 selected products.

## Machine Learning Results
### Validation Performance

Three forecasting approaches were evaluated on the validation set: Seasonal Naive, Linear Regression, and Random Forest.

| Model | MAE | RMSE | WAPE |
|---|---:|---:|---:|
| Random Forest | 8.360 | 11.976 | 31.458% |
| Linear Regression | 8.639 | 12.648 | 32.509% |
| Seasonal Naive | 9.946 | 16.489 | 37.428% |

Random Forest achieved the best validation performance across all three metrics and was selected as the primary machine learning model for the final test evaluation.

Linear Regression was included as a validation benchmark but was not included in the final test comparison.

### Final Test Performance

| Model | MAE | RMSE | WAPE |
|---|---:|---:|---:|
| Random Forest | 6.120 | 9.069 | 21.443% |
| Seasonal Naive | 7.671 | 11.636 | 26.877% |

The Random Forest model reduced WAPE by approximately 20.2% relative to the Seasonal Naive baseline.

This indicates that the engineered features and nonlinear model improved demand forecasting on the selected test period.

## Inventory Optimization Results

The following table compares the total inventory cost of the Random Forest point forecast and its cost-aware variant.

| Shortage/Holding Ratio | ML Point Forecast | ML Cost-Aware |
|---:|---:|---:|
| 1 | 1,713.74 | 1,744.73 |
| 2 | 2,625.90 | 2,581.05 |
| 5 | 5,362.41 | 3,966.02 |
| 10 | 9,923.25 | 5,081.02 |

At a shortage-to-holding cost ratio of 10, the cost-aware policy reduced total inventory cost by approximately **48.8%** relative to the ML point forecast policy.

### Service-Level Results

| Ratio | ML Point Fill Rate | ML Cost-Aware Fill Rate |
|---:|---:|---:|
| 1 | 88.59% | 84.66% |
| 2 | 88.59% | 90.81% |
| 5 | 88.59% | 96.03% |
| 10 | 88.59% | 97.52% |

At a cost ratio of 10, the cost-aware policy increased the fill rate from 88.59% to 97.52%.

This improvement was achieved by increasing average leftover inventory while substantially reducing average shortage.

## Key Findings

The experiments suggest that:

1. Better demand forecasting can improve inventory performance.
2. Forecast accuracy alone does not determine the best inventory decision.
3. The economic cost of stockouts strongly influences optimal order quantities.
4. Cost-aware inventory policies can substantially reduce total costs when shortage costs are high.
5. The best inventory policy depends on the operational cost structure.

The results illustrate the value of combining predictive modeling with decision optimization.

## Limitations

This project is a simplified research prototype.

Important limitations include:

- Only 10 products from one store are evaluated.
- The test period contains 28 days.
- Validation residual quantiles may be unstable due to the small validation sample.
- The inventory model assumes immediate replenishment.
- Inventory is evaluated independently for each day.
- Leftover inventory is not carried into the next day.
- Lead times, order constraints, and supplier capacity are not modeled.
- Holding and shortage costs are normalized rather than estimated from real business data.

Therefore, the results should be interpreted as an experimental demonstration rather than a production-ready inventory system.

## Project Structure

```text
ml-inventory-optimization/
│
├── data/
│
├── results/
│   ├── eda/
│   ├── modeling/
│   ├── final_evaluation/
│   ├── inventory/
│   └── final_charts/
│
├── src/
│   ├── inspect_data.py
│   ├── prepare_data.py
│   ├── eda.py
│   ├── feature_engineering.py
│   ├── train_models.py
│   ├── evaluation_test.py
│   ├── inventory_optimization.py
│   └── create_final_charts.py
│
└── README.md
```

## Visual Results

### Inventory Cost Comparison

![Inventory Cost Comparison](results/final_charts/total_cost_comparison.png)

### Cost vs Service Level

![Cost vs Fill Rate](results/final_charts/cost_vs_fill_rate.png)

### Inventory Trade-off

![Leftover vs Shortage](results/final_charts/leftover_vs_shortage.png)

## How to Run

Create and activate a Python virtual environment:

```bash
python -m venv .venv
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install the required packages:

```bash
pip install pandas numpy matplotlib scikit-learn
```

Run the project scripts in the following order:

```bash
python src/inspect_data.py
python src/prepare_data.py
python src/eda.py
python src/feature_engineering.py
python src/train_models.py
python src/evaluate_test.py
python src/inventory_optimization.py
python src/create_final_charts.py
```

The raw M5 dataset files must be placed in the expected data directory before running the pipeline.

## Conclusion

This project demonstrates a simple but meaningful connection between machine learning and operations research.

Machine learning provides demand forecasts, while inventory optimization translates those forecasts into economically informed decisions.

The experiments show that a cost-aware policy can outperform a point-forecast-based policy when stockout costs are high, highlighting the importance of decision-focused evaluation beyond traditional forecasting metrics.
