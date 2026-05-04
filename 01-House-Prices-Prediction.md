# 🏠 House Prices Prediction — TF-DF Gradient Boosted Trees

[![Kaggle](https://img.shields.io/badge/Kaggle-House%20Prices-blue?logo=kaggle)](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)
[![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)](https://www.python.org/)
[![TF-DF](https://img.shields.io/badge/TensorFlow%20Decision%20Forests-1.x-orange?logo=tensorflow)](https://www.tensorflow.org/decision_forests)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> Predicting residential home sale prices with a **Gradient Boosted Trees** model built on
> [TensorFlow Decision Forests](https://www.tensorflow.org/decision_forests).  
> Competition metric: **RMSLE** (Root Mean Squared Log Error).

---

## 📑 Table of Contents

- [Overview](#overview)
- [Pipeline](#pipeline)
- [Feature Engineering](#feature-engineering)
- [Model & Hyperparameters](#model--hyperparameters)
- [How to Run](#how-to-run)
- [Project Structure](#project-structure)
- [Results](#results)
- [Dependencies](#dependencies)

---

## Overview

This notebook is a solution to the Kaggle
[House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)
competition.

The Ames Housing dataset contains 79 explanatory variables describing almost every aspect of
residential homes. The goal is to predict the final sale price of each home.

**Key design decisions:**

| Decision | Rationale |
|----------|-----------|
| GBT instead of Random Forest | GBT iteratively corrects errors → lower bias |
| `log1p` target transform | Directly minimises RMSLE; stabilises variance |
| Manual hyperparameters (no template) | Full control over regularisation and depth |
| CPU-only (`CUDA_VISIBLE_DEVICES=-1`) | TF-DF does not use GPU — avoids misleading CUDA errors |

---

## Pipeline

```
Raw CSV
  │
  ├─ 1. Load Data
  ├─ 2. Outlier Removal      (GrLivArea > 4000 & SalePrice < 300 000)
  ├─ 3. Feature Engineering  (TotalSF, TotalBath, Age)
  ├─ 4. Log-Transform Target (log1p → RMSLE-aligned)
  ├─ 5. Build TF Datasets    (drop Id, cast to tf.data)
  ├─ 6. Train GBT Model
  ├─ 7. Predict + expm1      (back to real price space)
  └─ 8. Export submission.csv
```

---

## Feature Engineering

Three hand-crafted features are added on top of the original 79 columns:

| Feature | Formula | Why it helps |
|---------|---------|-------------|
| `TotalSF` | `GrLivArea + TotalBsmtSF` | Captures total living space above and below grade |
| `TotalBath` | `FullBath + 0.5×HalfBath + BsmtFullBath + 0.5×BsmtHalfBath` | Weighted bathroom count |
| `Age` | `YrSold − YearBuilt` | Age of the house at the time of sale |

Column names are also sanitised (`"."` and `" "` → `"_"`) to prevent TF-DF parsing errors.

---

## Model & Hyperparameters

```python
tfdf.keras.GradientBoostedTreesModel(
    task               = tfdf.keras.Task.REGRESSION,
    num_trees          = 2000,   # Large ensemble → lower variance
    shrinkage          = 0.02,   # Low learning rate → finer corrections
    max_depth          = 6,      # Moderate depth → balance bias/variance
    growing_strategy   = "BEST_FIRST_GLOBAL",
    min_examples       = 5,
    l1_regularization  = 0.05,   # Sparsity on leaf weights
    l2_regularization  = 0.05,   # Shrinks large leaf weights
)
```

---

## How to Run

### On Kaggle (recommended)

1. Fork or import the notebook to a Kaggle kernel.
2. Add the **House Prices** dataset via *Add Data*.
3. Click **Run All** — no GPU needed.

### Locally

```bash
pip install tensorflow tensorflow-decision-forests pandas numpy
jupyter notebook K1_house-prices-prediction-tfdf-rf.ipynb
```

> **Note:** Update the CSV paths from `/kaggle/input/...` to your local paths.

---

## Project Structure

```
.
├── K1_house-prices-prediction-tfdf-rf.ipynb   # Main notebook
├── README.md                                  # This file
└── submission.csv                             # Generated after running the notebook
```

---

## Results

| Metric | Value |
|--------|-------|
| Competition Metric | RMSLE |
| Model | Gradient Boosted Trees (TF-DF) |
| num_trees | 2 000 |
| Kaggle Score | *(run the notebook to generate)* |

---

## Dependencies

| Package | Version |
|---------|---------|
| Python | ≥ 3.9 |
| TensorFlow | ≥ 2.12 |
| tensorflow-decision-forests | ≥ 1.3 |
| pandas | ≥ 1.5 |
| numpy | ≥ 1.23 |

---

## License

This project is released under the [MIT License](LICENSE).
