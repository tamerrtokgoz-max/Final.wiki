# 🚀 Spaceship Titanic — Survival Prediction  
### Kaggle Competition: LightGBM + Advanced Feature Engineering + Hugging Face Deployment

## 🎯 Project Overview
This project is an end-to-end machine learning pipeline developed for the **Spaceship Titanic** Kaggle competition.  
The goal is to predict whether passengers aboard the spaceship were transported to an alternate dimension during a mysterious spacetime anomaly in the year 2912.

### Key Achievements
- Achieved **~81.8% Cross-Validation Accuracy** with strong generalization performance.
- Implemented a robust training pipeline using **10-Fold Stratified Cross-Validation** to reduce overfitting.
- Engineered **25+ meaningful features** including group behavior, spending profiles, and age segmentation.
- Deployed an interactive demo on **Hugging Face Spaces**.

---

## 🛠️ Tech Stack
- **Model:** LightGBM (Gradient Boosted Trees)
- **Validation:** Stratified K-Fold Cross-Validation (k=10)
- **Feature Engineering:** Pandas, NumPy
- **Deployment:** Gradio, Hugging Face Spaces
- **Serialization:** Joblib
- **Language:** Python 3.10

---

## 🧠 Methodology & Workflow

### 1. Exploratory Data Analysis (EDA)
- The target variable (`Transported`) is nearly balanced (~50.4% / ~49.6%).
- Spending-related features showed highly right-skewed distributions → `log1p` transformation was applied.
- Passengers in `CryoSleep=True` almost never spent money — a strong predictive signal.

### 2. Feature Engineering
More than 25 engineered features were created to improve model performance.

| Category | Engineered Features |
|---|---|
| **Group Features** | `GroupSize`, `IsAlone` |
| **Cabin Features** | `Deck`, `Side`, `Num` |
| **Spending Features** | `TotalSpend`, `LuxurySpend`, `EssentialSpend`, `LogTotalSpend`, `HasSpent`, `NoSpend` |
| **CryoSleep Features** | `CryoSpend_Conflict` (inconsistency signal) |
| **Age Features** | `IsChild`, `IsSenior`, `AgeBin` |

### 3. Model Architecture
- **LightGBM** was selected for its:
  - Native support for categorical variables
  - Fast training speed
  - High predictive performance
- Hyperparameters were manually tuned:
  - `num_leaves=31`
  - `max_depth=6`
  - `subsample=0.8`
- **Early Stopping** (150 rounds) was used to prevent unnecessary iterations.

### 4. Cross-Validation Strategy
- Applied **10-Fold Stratified K-Fold** to preserve class balance across folds.
- Used **Out-of-Fold (OOF)** predictions to measure true generalization performance.

---

## 📊 Results

| Metric | Score |
|---|---|
| OOF Accuracy | ~0.8178 |
| OOF AUC-ROC | ~0.885 |
| CV Accuracy (mean ± std) | 0.8178 ± 0.009 |

---

## 🐛 Fixes & Improvements Over the Original Notebook

> This notebook is an enhanced and production-ready version of the original implementation.

### Major Fixes
- ❌ Duplicate `preprocess()` functions (old version still active)  
  ✅ Replaced with a single clean preprocessing pipeline

- ❌ `PassengerId` was dropped too early, preventing group extraction  
  ✅ Corrected preprocessing order

- ❌ Boolean columns (`CryoSleep`, `VIP`) remained as strings  
  ✅ Properly converted to integer format

- ❌ LabelEncoders were not saved, making deployment impossible  
  ✅ Serialized using `joblib`

- ❌ No model artifacts were stored  
  ✅ Saved all deployment-ready artifacts

---

## 🔗 Project Links
- **Kaggle Notebook:** [Link to your Kaggle Notebook]
- **Live Demo (Hugging Face):** [Link to your HF Space]

---

## 📁 Repository Structure

```text
├── app.py                           # Gradio / Hugging Face Spaces application
├── requirements.txt                 # HF Spaces dependencies
├── spaceship_titanic_improved.ipynb # Enhanced Kaggle notebook
├── model_artifacts/
│   ├── lgbm_model.pkl               # Trained LightGBM model (best fold)
│   ├── label_encoders.pkl           # Label encoders for categorical features
│   └── feature_info.json            # Feature list and CV metrics
└── README.md
```

---

## 🚀 Local Installation

```bash
git clone https://github.com/username/spaceship-titanic
cd spaceship-titanic

pip install -r requirements.txt

# First run the notebook on Kaggle and download the model_artifacts/ folder
# Then launch the application:
python app.py
```

---

## 📬 Contact
If you have questions, suggestions, or would like to contribute, feel free to open an Issue or submit a Pull Request.
