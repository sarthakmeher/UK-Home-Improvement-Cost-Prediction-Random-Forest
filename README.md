# UK Home Improvement Cost Prediction Using Random Forest Classifier

## Overview

This project uses a **Random Forest Classifier** to predict the **typical cost (`typical_gbp`)** of UK home improvement jobs based on job characteristics and regional pricing factors.

Although `typical_gbp` is a numeric value, it is treated as a discrete class label (156 unique cost values) so the model predicts one of the typical costs observed in the training dataset.

---

## Dataset

**Source:** UK Home Improvement Cost Data 2026 (Costwise) — `uk_regional_costs_long.csv`

- **Size:** 600 rows (150 home improvement jobs × 4 UK regions)
- **Data Quality:** No missing values and no duplicate rows
- **Target Variable:** `typical_gbp` (strongly right-skewed, ranging from £15 to £78,000)
- **Features Used:** `region`, `region_multiplier`, `from_gbp`, `up_to_gbp`, `unit`

| Column | Description |
| --- | --- |
| `slug` | Unique job identifier (dropped) |
| `job` | Name of the home improvement job (dropped) |
| `region` | UK region where the work is done (label-encoded) |
| `region_multiplier` | Regional cost factor (London 1.30, South East / South West 1.15, Midlands / East 1.00, North / Scotland / Wales 0.92) |
| `from_gbp` | Minimum estimated cost in £ |
| `typical_gbp` | Typical estimated cost in £ (target) |
| `up_to_gbp` | Maximum estimated cost in £ |
| `unit` | Unit of the cost (e.g., per m², for the room, per window — label-encoded) |

---

## Project Workflow

1. Data loading and initial inspection (`info`, `describe`, missing values, duplicates, unique counts)
2. Exploratory Data Analysis (cost distributions, regional averages, multiplier boxplots, scatter plots, correlation heatmap)
3. Feature selection and Label Encoding for `region` and `unit`
4. 80/20 train-test split (`random_state=42`)
5. Random Forest Classifier training (`n_estimators=100`, `criterion='gini'`, `max_depth=None`, `min_samples_split=2`, `min_samples_leaf=1`)
6. Model evaluation using classification accuracy and regression error metrics
7. Feature importance analysis
8. New-job prediction and probability-based interpretation

---

## Repository Structure

| File | Description |
| --- | --- |
| `Random_Forest_Classifier_UK_Home_Improvement.ipynb` | Complete Jupyter notebook with code and outputs |
| `uk_regional_costs_long.csv` | Dataset |
| `README.md` | Project documentation |

---

## Results

### Model Evaluation (Test Set)

| Metric | Score | Interpretation |
| --- | --- | --- |
| **Accuracy (exact match)** | 0.175 (17.5%) | Low due to 156 sparse classes; near-misses count as errors |
| **MAE** | £837.75 | Average absolute prediction miss |
| **MSE** | 9,177,615 | Amplifies large-ticket outliers |
| **RMSE** | £3,029.46 | Reflects sensitivity to high-cost tail values |
| **R² Score** | 0.886 | Strong variance capture driven mainly by cost bounds |

### Overfitting Check

| Metric | Train | Test |
| --- | --- | --- |
| **Accuracy** | 0.9875 (98.8%) | 0.175 (17.5%) |
| **R² Score** | 0.99998 | 0.886 |

### Feature Importance

| Feature | Importance |
| --- | --- |
| `up_to_gbp` | 0.354 |
| `from_gbp` | 0.312 |
| `unit` | 0.199 |
| `region_multiplier` | 0.070 |
| `region` | 0.065 |

---

## New-Job Prediction Analysis

- **Input:** *Kitchen Renovation* | Region: **London** | Multiplier: **1.20** | Range: **£8,000 – £25,000** | Unit: **for the room**
- **Predicted Typical Cost:** **£11,500**
- **Explanation:** Each of the 100 trees votes for one seen typical cost. The majority vote was **£11,500** (matching the *Wet room* job in London: £6,500–£21,000, `for the room`), followed by secondary votes for **£16,000** and **£18,000**.
- **Note:** The assignment specifies `1.20` as the London multiplier, whereas the dataset uses `1.30`.

---

## Key Takeaways & Recommendations

- **Right-skewed pricing:** Job costs span £15 to £78,000, with London highest and North / Scotland / Wales lowest.
- **High-cardinality target limits exact accuracy:** With 156 distinct classes across 600 rows, exact-match accuracy is only 17.5%, even though predicted costs stay close to actual values (MAE ≈ £838, R² = 0.886).
- **Severe overfitting:** Unconstrained trees (`max_depth=None`, `min_samples_leaf=1`) memorize the training data (98.8% train vs. 17.5% test accuracy).
- **Bounds dominate predictions:** `up_to_gbp` and `from_gbp` account for 66.6% of total feature importance, followed by `unit` (19.9%).
- **Recommended improvement:** Use a **Random Forest Regressor** for continuous cost prediction, apply regularization (`max_depth`, `min_samples_leaf`) with cross-validation, or bin `typical_gbp` into cost tiers if classification is required.

---

## Tools Used

- Python
- Pandas & NumPy
- Matplotlib & Seaborn
- Scikit-learn
- Google Colab
