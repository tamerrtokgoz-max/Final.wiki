# 📈 Stock Market Signal Prediction — Next Day Returns

An end-to-end Machine Learning project for predicting next-day stock market return signals using advanced feature engineering and XGBoost.

This project was developed for a Kaggle-style financial prediction competition and focuses on robust tabular modeling for noisy time-series market data.

---

# 🚀 Project Overview

The goal of this project is to predict whether a stock's next-day return signal will be positive or negative using technical indicators and engineered financial features.

The solution includes:
- Financial feature engineering
- Volatility and momentum interactions
- RSI and Bollinger Band signal combinations
- Volume acceleration analysis
- XGBoost ensemble modeling
- Cross-validation evaluation
- Kaggle submission generation

---

# 🛠️ Technologies Used

| Category | Tools |
|---|---|
| Language | Python 3 |
| ML Framework | XGBoost |
| Data Processing | Pandas, NumPy, Polars |
| Validation | Scikit-learn |
| Metrics | ROC-AUC |
| Environment | Kaggle / Jupyter Notebook |

---

# 📂 Dataset

Competition dataset includes:

train.csv  
test.csv

Target variable:

target

Additional identifiers:

id  
stock_id

---

# 📊 Workflow

## 1. Data Loading

```python
df_train = pd.read_csv('train.csv')
df_test = pd.read_csv('test.csv')
```

---

## 2. Exploratory Data Analysis

The project performs:
- Dataset inspection
- Missing value analysis
- Statistical summaries
- Feature distribution review

---

## 3. Feature Engineering

Custom financial signals were engineered using Polars for high-performance processing.

### Engineered Features

| Feature | Description |
|---|---|
| vol_mom_interaction | Volatility × Momentum interaction |
| rsi_bb_signal | RSI × Bollinger Band position |
| volume_acceleration | Short-term vs long-term volume acceleration |
| short_term_avg_return | Average short-term return signal |

Example:

```python
(pl.col('volatility_20d') * pl.col('momentum_20d')).alias('vol_mom_interaction')
```

---

# 🧠 Modeling Strategy

## XGBoost Binary Classification

The model uses:

```python
xgb.XGBClassifier()
```

### Key Parameters

| Parameter | Value |
|---|---|
| Objective | binary:logistic |
| Eval Metric | AUC |
| Max Depth | 8 |
| Learning Rate | 0.01 |
| Subsample | 0.8 |
| Colsample Bytree | 0.8 |
| Early Stopping | 100 |
| Tree Method | hist |

---

# 🔁 Cross Validation

The project uses:

```python
KFold(n_splits=5)
```

Benefits:
- More stable validation
- Reduced overfitting risk
- Better generalization estimates

---

# 📈 Evaluation Metric

Primary competition metric:

ROC-AUC

Validation example:

```python
roc_auc_score(y_va, fold_preds)
```

---

# 📦 Submission Generation

Predictions are averaged across folds and exported as:

submission.csv

Format:

```python
submission = pd.DataFrame({
    'id': df_test['id'],
    'target': test_preds
})
```

---

# ⚡ Performance Optimizations

## Polars Integration
Polars was used instead of pure Pandas for faster feature engineering on large datasets.

## Histogram Tree Method
XGBoost hist tree method significantly speeds up training.

```python
'tree_method': 'hist'
```

---

# 📁 Project Structure

```bash
├── stock_market_signal_predict_ndr.py
├── train.csv
├── test.csv
├── submission.csv
└── README.md
```

---

# ▶️ Run Locally

## Install Dependencies

```bash
pip install pandas numpy polars scikit-learn xgboost
```

---

## Execute Script

```bash
python stock_market_signal_predict_ndr.py
```

---

# 📊 Model Strengths

✅ Handles noisy financial data  
✅ Strong tabular learning performance  
✅ Efficient feature engineering  
✅ Robust validation pipeline  
✅ Fast training with histogram trees

---

# ⚠️ Common Challenges

| Challenge | Solution |
|---|---|
| Financial noise | Regularization + cross-validation |
| Overfitting | Early stopping + subsampling |
| Slow preprocessing | Polars optimization |
| Validation leakage | KFold structure |

---

# 📌 Future Improvements

Potential upgrades:
- Time-series cross validation
- LightGBM ensemble
- CatBoost comparison
- Optuna hyperparameter tuning
- Feature importance analysis
- SHAP explainability
- GPU acceleration

---

# 🏆 Competition Goal

Predict next-day market return signals with high ROC-AUC performance using engineered technical indicators and ensemble tree methods.

---

# 👨‍💻 Author

Created for:
- Kaggle competitions
- Quantitative finance experimentation
- Machine learning portfolio projects
- Financial ML research

---

# 📄 License

This project is open-source and intended for educational and research purposes.
