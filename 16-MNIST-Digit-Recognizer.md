# 🔢 MNIST Digit Recognizer — Birth of Vision
### *From Pixels to Intelligence: A Complete ML Pipeline on the Kaggle MNIST Dataset*

## 🚀 Project Overview

This project tackles the classic **MNIST Digit Recognition** challenge from Kaggle, taking a
deliberately classical ML approach (no deep learning) to achieve strong results through solid
feature engineering and gradient boosting.

The full journey — from raw pixel data to a live interactive demo — is documented in a narrative
Jupyter notebook styled as a cinematic story.

**Key Achievements:**
- **~96.1% validation accuracy** with XGBoost — no CNN required.
- End-to-end feature engineering: zero-variance removal → normalization → PCA.
- Clean, artifact-based model serialization ready for deployment.
- Live interactive demo deployed on **Hugging Face Spaces** (draw a digit, get a prediction).

---

## 🛠️ Tech Stack

| Area | Tools |
|---|---|
| **Language** | Python 3.10+ |
| **ML Framework** | XGBoost 2.x |
| **Feature Engineering** | scikit-learn (PCA, train_test_split) |
| **Visualization** | matplotlib, seaborn |
| **Deployment** | Gradio, Hugging Face Spaces |
| **Serialization** | joblib |

---

## 🧠 Methodology & Workflow

### 1. Exploratory Data Analysis
- Verified data health: no missing values, no duplicates.
- Identified **76 zero-variance pixels** that carry no information.
- Visualized label distribution and sample digit images.

### 2. Feature Engineering Pipeline

```
Raw pixels (784)
   → Remove zero-variance columns  →  708 features
   → Normalize to [0, 1]
   → PCA (150 components)          →  94.9% variance retained
```

PCA dramatically reduces dimensionality while keeping almost all signal, which prevents overfitting
and speeds up XGBoost training significantly.

### 3. Model — XGBoost Classifier

Key hyperparameters:

| Parameter | Value | Reason |
|---|---|---|
| `n_estimators` | 500 | Enough capacity with early stopping |
| `max_depth` | 7 | Captures complex pixel interactions |
| `learning_rate` | 0.1 | Standard; early stopping controls overfitting |
| `subsample` | 0.8 | Reduces variance |
| `colsample_bytree` | 0.8 | Feature-level regularization |
| `early_stopping_rounds` | 30 | Stops at best generalization |
| `tree_method` | hist | Fastest CPU training |

Training uses stratified 80/20 train-validation split.

### 4. Evaluation

- **Validation Accuracy: ~96.13%**
- Per-class precision, recall and F1-score all above 0.94.
- Confusion matrix shows the hardest confusions are between visually similar digits (e.g. 4 vs 9, 3 vs 5).

---

## 📊 Results Summary

| Metric | Value |
|---|---|
| Validation Accuracy | **~96.1%** |
| Best XGBoost Iteration | ~273 |
| PCA Variance Retained | 94.9% |
| Features After PCA | 150 |

---

## 📁 Repository Structure

```
├── birth-of-vision-improved.ipynb  # Full narrative ML pipeline notebook
├── app.py                          # Gradio demo for Hugging Face Spaces
├── requirements.txt                # Dependencies
├── hf_artifacts/                   # Generated after running the notebook
│   ├── xgb_model.pkl               # Trained XGBoost model
│   ├── pca.pkl                     # Fitted PCA transformer
│   └── nonzero_mask.pkl            # Boolean mask for zero-variance removal
└── README.md
```

---

## ⚡ Quick Start

### Run the notebook (Kaggle or locally)

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/birth-of-vision.git
cd birth-of-vision

# 2. Install dependencies
pip install -r requirements.txt

# 3. Place train.csv in the project root (download from Kaggle)
# 4. Run the notebook — it will generate hf_artifacts/ automatically
jupyter notebook birth-of-vision-improved.ipynb
```

### Run the Gradio demo locally

```bash
python app.py
# Open http://localhost:7860
```

---

## 🤗 Deploy to Hugging Face Spaces

1. Create a new **Gradio** Space on [huggingface.co/spaces](https://huggingface.co/spaces).
2. Upload these files:
   - `app.py`
   - `requirements.txt`
   - `hf_artifacts/` folder (the three `.pkl` files)
3. The Space will build automatically and your demo will be live.

---

## 🔗 Project Links

- **Kaggle Competition:** [Digit Recognizer](https://www.kaggle.com/competitions/digit-recognizer)
- **Live Demo:** [Hugging Face Space](#) *(add your link here)*
- **Kaggle Notebook:** [Link](#) *(add your link here)*

---

## 📝 Notebook Narrative

The notebook is written as a cinematic journey through the data science process:

| Chapter | Theme |
|---|---|
| 1 — The World Before Vision | Introducing raw pixel data |
| 2 — The First Realization | Dataset shape and structure |
| 3 — Seeing Patterns | EDA and visualizations |
| 4 — Cleaning the Noise | Zero-variance removal |
| 5 — Normalization | Scaling pixels to [0,1] |
| 6 — Dimensional Compression | PCA explained |
| 7 — Training the Brain | XGBoost training loop |
| 8 — Judgment Day | Evaluation metrics |
| 9 — Creation of Output | Saving model artifacts |

---

## 🙋 Author

Built as a learning project exploring the full ML lifecycle: data → features → model → evaluation → deployment.

> *"This was never about digits. It was about turning noise into meaning."*
