# 🌱 Irrigation Need Prediction with LightGBM
### An End-to-End ML Project: From Kaggle Competition to Live Deployment

## 🚀 Project Overview
This project tackles agricultural water management by predicting **irrigation need levels (Low / Medium / High)** from environmental and soil sensor data. Built for **Kaggle Playground Series Season 6, Episode 4**, the pipeline combines domain-driven feature engineering with a tuned LightGBM classifier and ships as an interactive Gradio app on Hugging Face Spaces.

**Key Achievements:**
- **~97% Balanced Accuracy** across 5-fold Stratified CV.
- **30+ hand-crafted agricultural features** across 9 domain categories.
- Clean, leakage-free preprocessing pipeline exported with `joblib`.
- Live interactive demo deployed on **Hugging Face Spaces**.

---

## 🛠️ Tech Stack
| Category | Tools |
|---|---|
| **Language** | Python 3.10 |
| **ML Framework** | LightGBM, scikit-learn |
| **Data** | pandas, NumPy |
| **Visualization** | Seaborn, Matplotlib |
| **Deployment** | Gradio, Hugging Face Spaces |
| **Serialization** | joblib |

---

## 🧠 Methodology & Workflow

### 1. Exploratory Data Analysis
- KDE distribution plots (train vs. test) for all numerical features.
- Categorical frequency analysis to detect train/test drift.
- Correlation heatmap to identify redundant features.

### 2. Advanced Feature Engineering (10 Categories)
Domain knowledge from agronomy was translated into 30+ computed features:

| Category | Example Features |
|---|---|
| **Climate** | `evapotranspiration_index`, `heat_stress`, `cool_stress`, `wind_effect` |
| **Water Balance** | `total_water_input`, `water_deficit`, `drought_index` |
| **Soil Engineering** | `soil_retention_factor`, `effective_soil_moisture`, `soil_water_buffer` |
| **Crop Stage** | `stage_numeric`, `is_critical_stage`, `critical_water_need` |
| **Soil Chemistry** | `optimal_ph`, `nutrient_index`, `ph_deviation` |
| **Mulching Effect** | `mulch_binary`, `sun_exposure_adjusted`, `evaporation_control` |
| **Environmental Combo** | `env_key_code` (Region × Season × SoilType hash) |
| **Advanced Interactions** | `temp_moisture_ratio`, `water_efficiency`, `climate_severity` |

### 3. Preprocessing Pipeline
- **OrdinalEncoder** with `handle_unknown='use_encoded_value'` for robust unseen-category handling.
- `ColumnTransformer` + `Pipeline` architecture — fit only on train, transform on test (no leakage).
- All artifacts serialized with `joblib` for reproducible inference.

### 4. Model — LightGBM Multiclass Classifier
- **Objective:** `multiclass` (3 classes)
- **Metric:** `multi_logloss` with `balanced_accuracy_score` for evaluation
- **Key Params:** `num_leaves=42`, `max_depth=9`, `learning_rate=0.018`, `bagging_fraction=0.8`
- **Regularization:** `lambda_l2=0.3`, `min_gain_to_split=0.01`
- **Training:** `n_estimators=5000` with `early_stopping_rounds=100`
- `class_weight='balanced'` to handle any class imbalance

### 5. Cross-Validation Strategy
- **StratifiedKFold** (5 folds, `random_state=42`) to preserve class distribution.
- Out-of-Fold (OOF) predictions for unbiased evaluation.
- Test predictions averaged across all folds (ensemble effect).

---

## 📊 Results

| Metric | Score |
|---|---|
| **CV Mean Balanced Accuracy** | ~0.9696 |
| **CV Std** | ~0.0007 |
| **OOF Balanced Accuracy** | ~0.9695 |

---

## 🔗 Project Links
- **Kaggle Notebook:** [Link to Kaggle Notebook]
- **Live Demo (Hugging Face):** [Link to HF Space]

---

## 🐛 Bugs Fixed vs. Original Notebook
| # | Bug | Fix |
|---|---|---|
| 1 | `skf` (StratifiedKFold) never defined — training loop crashed | Added `skf = StratifiedKFold(n_splits=5, ...)` |
| 2 | `X_test_final = pd.DataFrame(..., columns=X.columns)` — X was numpy, had no `.columns` | Converted `X` to DataFrame early; used `feature_columns` list |
| 3 | `MultiColumnLabelEncoder` defined twice — second definition overwrote first silently | Removed duplicate; kept the `BaseEstimator` version |
| 4 | GPU params (`device='gpu'`) hardcoded — breaks on CPU (Kaggle, HF Spaces) | Removed GPU params; added `n_jobs=-1` for CPU parallelism |
| 5 | `env_key` (raw string) passed to OrdinalEncoder — caused dtype errors | Dropped `env_key` after creating `env_key_code` |
| 6 | `test_transform` used before assignment | Cleaned up variable scope; unified into `X_test_proc` |
| 7 | Last fold model saved (not best fold) | Save `models[argmax(scores)]` — the best fold model |
| 8 | `feature_columns.pkl` not exported — inference column order undefined | Added `joblib.dump(feature_columns, 'feature_columns.pkl')` |

---

## 📁 Repository Structure
```text
├── app.py                    # Gradio app — Hugging Face deployment
├── requirements.txt          # HF Spaces dependencies
├── irrigation-need-fixed.ipynb  # Cleaned & improved Kaggle notebook
├── models/
│   ├── lgbm_model.pkl        # Best-fold LightGBM classifier
│   ├── preprocessor.pkl      # Fitted OrdinalEncoder pipeline
│   ├── label_encoder.pkl     # Target LabelEncoder (Low/Med/High ↔ 0/1/2)
│   └── feature_columns.pkl   # Column order list for inference
└── README.md
```

---

## ⚡ Quick Start (Local)

```bash
# 1. Kütüphaneleri yükle
pip install -r requirements.txt

# 2. Modeli Kaggle'da eğit, .pkl dosyalarını models/ klasörüne koy

# 3. Uygulamayı çalıştır
python app.py
```

---

## 🗺️ Hugging Face Deployment

1. Yeni bir **Space** oluştur (Gradio SDK).
2. `app.py`, `requirements.txt` ve dört `.pkl` dosyasını yükle.
3. Space otomatik olarak başlar — demo hazır!
