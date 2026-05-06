# 🚲 Bike Sharing Demand Prediction
### End-to-End Machine Learning Project: From Kaggle Competition to Live Demo

## 🚀 Project Overview
This project is a complete machine learning solution developed to predict hourly bike rental demand in Washington D.C.'s bike-sharing system. Based on the **Kaggle Bike Sharing Demand** competition, the project covers the full ML lifecycle — from data preprocessing and feature engineering to model optimization and live deployment.

### Key Achievements
- Conducted comprehensive **Exploratory Data Analysis (EDA)** for deeper data understanding.
- Engineered **21 total features**, including rush-hour indicators, humidity-wind interactions, and temperature clustering.
- Performed **hyperparameter optimization with Optuna** using 50 trials.
- Achieved **0.28 RMSLE** validation score using **LightGBM**.
- Deployed a live interactive demo on **Hugging Face Spaces** using **Gradio**.

---

## 🛠️ Tech Stack
- **Model:** LightGBM Regressor
- **Optimization:** Optuna (TPE Sampler, 50 Trials)
- **Data Processing:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Deployment:** Gradio, Hugging Face Spaces
- **Model Serialization:** Joblib
- **Language:** Python 3.10+

---

## 🧠 Methodology & Workflow

### 1. Exploratory Data Analysis
- Hourly rental demand revealed two major peaks:
  - Morning commute (~08:00)
  - Evening commute (~17:00–18:00)
- Seasonal analysis showed:
  - Highest demand in autumn
  - Lowest demand in winter
- The target variable (`count`) exhibited a heavily right-skewed distribution, so a `log1p` transformation was applied.

### 2. Feature Engineering
Added **9 advanced engineered features** beyond the original notebook.

| Feature | Description |
|---|---|
| `is_rush_morning` | Morning rush-hour flag (07–09) |
| `is_rush_evening` | Evening rush-hour flag (17–19) |
| `is_daytime` | Daytime indicator (06–22) |
| `is_weekend` | Weekend flag |
| `quarter` | Quarter of the year (1–4) |
| `temp_bin` | Categorized temperature range (0–3) |
| `hum_wind` | Humidity × wind speed interaction |
| `temp_diff` | Difference between real and felt temperature |

### 3. Hyperparameter Optimization (Optuna)
Optimized the following parameters using Optuna search space:
- `n_estimators` (300–2000)
- `learning_rate` (log-uniform)
- `num_leaves` (20–200)
- `max_depth`
- `min_child_samples`
- `subsample`
- `colsample_bytree`
- L1/L2 regularization (`reg_alpha`, `reg_lambda`)

### 4. Model Training & Early Stopping
The final model was trained using the best parameters found by Optuna.

#### Stage 1
- Validation with early stopping (50 patience rounds)
- Performance confirmation on validation set

#### Stage 2
- Retraining on the full dataset for final submission generation

---

## 📊 Results

| Metric | Score |
|---|---|
| **Validation RMSLE** | **0.2857** |
| Validation MAE | ~35 bikes |
| Validation R² | ~0.91 |

> The original notebook achieved a similar RMSLE using only 13 features. The enhanced feature engineering and Optuna optimization further improved model robustness and consistency.

---

## 🌐 Live Demo (Hugging Face Spaces)
The application can generate real-time rental demand predictions using:
- Date & Time
- Season
- Weather Conditions
- Temperature
- Humidity
- Wind Speed
- Holiday / Working Day information

**Demo → [Link to your HF Space]**

---

## 📁 Repository Structure

```text
├── app.py                    # Gradio deployment application
├── requirements.txt          # Hugging Face Spaces dependencies
├── bike-share-improved.ipynb # Enhanced research notebook
├── bike_model.pkl            # Trained LightGBM model (joblib)
├── feature_cols.pkl          # Feature list (joblib)
└── README.md                 # Project documentation
```

---

## 🚀 Local Installation

```bash
git clone https://huggingface.co/spaces/<username>/bike-sharing-demand
cd bike-sharing-demand

pip install -r requirements.txt

python app.py
```

---

## 📌 Notes
- `bike_model.pkl` and `feature_cols.pkl` are automatically generated in the final notebook cell.
- When deploying to Hugging Face Spaces, simply place these files in the same directory as `app.py`.
- `train.csv` and `test.csv` should be located in the notebook directory for local execution.

---

## 📬 Contact
If you have questions, suggestions, or would like to contribute, feel free to open an Issue or submit a Pull Request.
