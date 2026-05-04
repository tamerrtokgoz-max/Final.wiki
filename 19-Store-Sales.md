<html>
<body>
<!--StartFragment--><html><head></head><body><h1>🛒 Store Sales Time Series Forecasting</h1>
<h3>An End-to-End Tabular ML Project: From Kaggle Competition to Live Deployment</h3>
<h2>🚀 Project Overview</h2>
<p>This project tackles the <strong><a href="https://www.kaggle.com/competitions/store-sales-time-series-forecasting">Kaggle Store Sales Time Series Forecasting</a></strong> competition, where the goal is to predict daily sales across <strong>54 stores</strong> and <strong>33 product families</strong> of Corporación Favorita, a large Ecuadorian grocery retailer.</p>
<p>The project evolves from a baseline notebook into a fully featured ML pipeline with holiday effects, oil price signals, transaction history, and rich lag/rolling features — all deployed as an interactive demo on Hugging Face Spaces.</p>
<p><strong>Key Achievements:</strong></p>
<ul>
<li>Engineered <strong>30+ features</strong> including lag, rolling window, EWM, transaction, and oil-price signals.</li>
<li>Added <strong>holiday event</strong> and <strong>payday</strong> calendar features to capture demand spikes.</li>
<li>Achieved <strong>Validation RMSLE ≈ 0.438</strong> with a tuned LightGBM model.</li>
<li>Deployed a live interactive demo on <strong>Hugging Face Spaces</strong>.</li>
</ul>
<hr>
<h2>🛠️ Tech Stack</h2>
<ul>
<li><strong>Model:</strong> LightGBM (GBDT)</li>
<li><strong>Feature Engineering:</strong> Pandas, NumPy</li>
<li><strong>Evaluation:</strong> RMSLE (Root Mean Squared Log Error)</li>
<li><strong>Hyperparameter Tuning:</strong> Manual grid-search with early stopping</li>
<li><strong>Deployment:</strong> Gradio, Hugging Face Spaces</li>
<li><strong>Language:</strong> Python 3.12</li>
</ul>
<hr>
<h2>🧠 Methodology &amp; Workflow</h2>
<h3>1. Data Sources Used</h3>
<p>All CSV files from the competition are utilized:</p>

File | Description
-- | --
train.csv | Daily sales per store/family (2013–2017)
test.csv | Target period to predict (Aug 2017)
stores.csv | Store metadata: city, state, type, cluster
oil.csv | Daily WTI crude oil prices
holidays_events.csv | National/regional holidays
transactions.csv | Daily transaction counts per store


<hr>
<h2>🚀 Hugging Face Spaces Deployment</h2>
<p>The trained model is deployed as an interactive Gradio app on Hugging Face Spaces.</p>
<p><strong>Input:</strong> Store number, product family, date, oil price, holiday flag, past average sales<br>
<strong>Output:</strong> Predicted daily sales (in units)</p>
<h3>Running Locally</h3>
<pre><code class="language-bash">git clone https://huggingface.co/spaces/YOUR_USERNAME/store-sales-forecast
cd store-sales-forecast
pip install -r requirements.txt
python app.py
</code></pre>
<hr>
<h2>🔗 Project Links</h2>
<ul>
<li><strong>Kaggle Notebook:</strong> [Link to your Kaggle Notebook]</li>
<li><strong>Live Demo (Hugging Face):</strong> [Link to your HF Space]</li>
</ul>
<hr>
<h2>📁 Repository Structure</h2>
<pre><code class="language-text">├── app.py                          # Gradio deployment script (HF Spaces)
├── requirements.txt                # Dependencies for HF Spaces
├── lgb_store_sales.txt             # Trained LightGBM model (binary)
├── notebooks/
│   └── store_sales_improved.ipynb  # Full training pipeline
└── README.md                       # Project documentation
</code></pre>
<hr>
<h2>💡 Potential Next Steps</h2>
<ul>
<li><strong>Ensemble:</strong> Combine LightGBM with a linear trend model per store-family pair.</li>
<li><strong>Neural approaches:</strong> Try TFT (Temporal Fusion Transformer) or N-BEATS for long-range patterns.</li>
<li><strong>Per-family models:</strong> Train separate models for high-variance families (e.g., PRODUCE, BEVERAGES).</li>
<li><strong>Hyperparameter optimization:</strong> Add Optuna integration for automated tuning.</li>
</ul></body></html><!--EndFragment-->
</body>
</html># 🛒 Store Sales Time Series Forecasting
### An End-to-End Tabular ML Project: From Kaggle Competition to Live Deployment

## 🚀 Project Overview
This project tackles the **[[Kaggle Store Sales Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting)](https://www.kaggle.com/competitions/store-sales-time-series-forecasting)** competition, where the goal is to predict daily sales across **54 stores** and **33 product families** of Corporación Favorita, a large Ecuadorian grocery retailer.

The project evolves from a baseline notebook into a fully featured ML pipeline with holiday effects, oil price signals, transaction history, and rich lag/rolling features — all deployed as an interactive demo on Hugging Face Spaces.

**Key Achievements:**
- Engineered **30+ features** including lag, rolling window, EWM, transaction, and oil-price signals.
- Added **holiday event** and **payday** calendar features to capture demand spikes.
- Achieved **Validation RMSLE ≈ 0.438** with a tuned LightGBM model.
- Deployed a live interactive demo on **Hugging Face Spaces**.

---

## 🛠️ Tech Stack
- **Model:** LightGBM (GBDT)
- **Feature Engineering:** Pandas, NumPy
- **Evaluation:** RMSLE (Root Mean Squared Log Error)
- **Hyperparameter Tuning:** Manual grid-search with early stopping
- **Deployment:** Gradio, Hugging Face Spaces
- **Language:** Python 3.12

---

## 🧠 Methodology & Workflow

### 1. Data Sources Used
All CSV files from the competition are utilized:

| File | Description |
|------|-------------|
| `train.csv` | Daily sales per store/family (2013–2017) |
| `test.csv` | Target period to predict (Aug 2017) |
| `stores.csv` | Store metadata: city, state, type, cluster |
| `oil.csv` | Daily WTI crude oil prices |
| `holidays_events.csv` | National/regional holidays |
| `transactions.csv` | Daily transaction counts per store |

> **Baseline gap fixed:** The original notebook only used `train.csv`, `test.csv`, `oil.csv`, and `stores.csv`. This version adds holidays and transactions, significantly improving signal quality.

### 2. Feature Engineering
A comprehensive set of features is constructed from the merged dataset:

- **Time Features:** month, day of week, day of month, week of year, quarter, is_weekend, is_payday, is_month_start
- **Calendar Features:** is_holiday (national holidays from `holidays_events.csv`)
- **External Signal:** oil_price, oil_ma7 (7-day moving average of WTI crude)
- **Lag Features:** sales lagged 16, 21, 28, 35, 42 days *(16-day minimum to prevent leakage into the 16-day test horizon)*
- **Rolling Statistics:** rolling mean & std over 7, 14, 28-day windows
- **Exponential Weighted Mean:** EWM with α=0.4 for recency-sensitive smoothing
- **Transaction Features:** txn_lag16, txn_roll7 — store footfall as a demand proxy

### 3. Model Architecture
- **Algorithm:** LightGBM GBDT with `regression_l1` objective (MAE loss — robust to outliers)
- **Key Hyperparameters:** `num_leaves=127`, `learning_rate=0.05`, `feature_fraction=0.8`, `bagging_fraction=0.8`, L1/L2 regularization
- **Training Strategy:** Time-based train/validation split at `2017-07-01` to simulate the actual forecasting scenario
- **Early Stopping:** 150 rounds patience to prevent overfitting

### 4. Key Bug Fixes vs. Baseline
| Issue | Baseline | Fixed Version |
|-------|----------|---------------|
| Missing data sources | Only 4 CSVs used | All 6 CSVs used |
| Negative predictions | Not handled | `np.clip(preds, 0, None)` applied |
| Feature count | 14 features | 30 features |
| Validation split | 2017-08-01 (too short) | 2017-07-01 (larger, more robust) |
| Reproducibility | No seed | `SEED=42` everywhere |
| Memory usage | float64/int64 | Downcast to float32/int32 |
| Model persistence | Not saved | Saved as `lgb_store_sales.txt` |

---

## 📊 Results

| Metric | Value |
|--------|-------|
| **Validation RMSLE** | **≈ 0.438** |
| Best Iteration | ~350 |
| Feature Count | 30 |
| Train Size | ~2.8M rows |
| Loss Function | MAE (L1 Regression) |

---

## 🚀 Hugging Face Spaces Deployment

The trained model is deployed as an interactive Gradio app on Hugging Face Spaces.

**Input:** Store number, product family, date, oil price, holiday flag, past average sales  
**Output:** Predicted daily sales (in units)

### Running Locally
```bash
git clone https://huggingface.co/spaces/YOUR_USERNAME/store-sales-forecast
cd store-sales-forecast
pip install -r requirements.txt
python app.py
```

---

## 🔗 Project Links
- **Kaggle Notebook:** [Link to your Kaggle Notebook]
- **Live Demo (Hugging Face):** [Link to your HF Space]

---

## 📁 Repository Structure
```text
├── app.py                          # Gradio deployment script (HF Spaces)
├── requirements.txt                # Dependencies for HF Spaces
├── lgb_store_sales.txt             # Trained LightGBM model (binary)
├── notebooks/
│   └── store_sales_improved.ipynb  # Full training pipeline
└── README.md                       # Project documentation
```

---

## 💡 Potential Next Steps
- **Ensemble:** Combine LightGBM with a linear trend model per store-family pair.
- **Neural approaches:** Try TFT (Temporal Fusion Transformer) or N-BEATS for long-range patterns.
- **Per-family models:** Train separate models for high-variance families (e.g., PRODUCE, BEVERAGES).
- **Hyperparameter optimization:** Add Optuna integration for automated tuning.