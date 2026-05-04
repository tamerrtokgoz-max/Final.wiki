# 🏎️ F1 Pit Stop Prediction — Kaggle Playground Series S6E5

[![Kaggle](https://img.shields.io/badge/Kaggle-Playground%20S6E5-blue?logo=kaggle)](https://www.kaggle.com/competitions/playground-series-s6e5)
[![Python](https://img.shields.io/badge/Python-3.10%2B-yellow?logo=python)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.x-orange)](https://xgboost.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Binary classification task:** Given live race telemetry for a driver, predict whether they will make a pit stop on the **next lap**.  
> Evaluation metric: **ROC-AUC**

---

## 📁 Repository Structure

```
f1-pit-stops/
├── f1-pit-stops.ipynb      # Main Kaggle notebook (training + submission)
├── app.py                  # Gradio demo (HuggingFace Space)
├── requirements.txt        # Python dependencies
└── README.md
```

---

## 🔍 Problem Description

Formula 1 pit stop timing is one of the most critical strategic decisions in a race. This competition provides lap-by-lap telemetry — tyre life, compound, lap times, race progress, degradation — and asks us to predict one lap in advance whether a driver will pit.

| Column | Description |
|---|---|
| `LapNumber` | Current lap number |
| `TyreLife` | Laps on current tyre set |
| `Compound` | Tyre compound (SOFT / MEDIUM / HARD) |
| `LapTime (s)` | Lap time in seconds |
| `RaceProgress` | Fraction of race completed (0–1) |
| `Cumulative_Degradation` | Accumulated tyre degradation |
| `PitNextLap` | **Target** — 1 if driver pits next lap |

---

## ⚙️ Approach

### Feature Engineering
| Feature | Description |
|---|---|
| `TyreUseRatio` | `TyreLife / (LapNumber + 1)` — how much of the stint has been used |
| `RemainingRace` | `1 - RaceProgress` — how much race is left |
| `Degradation_Rate` | `Cumulative_Degradation / (TyreLife + 1)` — per-lap degradation rate |
| `Is_Late_Race` | Binary flag: `RaceProgress > 0.8` |
| `Avg_LapTime_Driver` | Mean lap time per driver (fitted on train only) |

### Model
- **XGBoost** (`binary:logistic`, `tree_method='hist'`)
- **5-fold Stratified Cross-Validation** with Out-of-Fold (OOF) predictions
- `early_stopping_rounds=100` to prevent overfitting

### Data Leakage Prevention
`LabelEncoder` is fitted **exclusively on training data** and then applied to the test set. Unseen categories in test are mapped to `-1`.

---

## 🚀 How to Run

### On Kaggle
1. Upload `f1-pit-stops.ipynb` to a new Kaggle notebook.
2. Add the competition dataset as a data source.
3. Run all cells — `submission.csv` will be generated automatically.

### Locally
```bash
pip install xgboost scikit-learn pandas numpy matplotlib seaborn
jupyter notebook f1-pit-stops.ipynb
```

---

## 📦 Requirements

```
xgboost>=2.0
scikit-learn>=1.3
pandas>=2.0
numpy>=1.24
matplotlib>=3.7
seaborn>=0.12
```

---

## 📊 Results

| Metric | Score |
|---|---|
| OOF ROC-AUC | TBD after run |

---

## 🤗 HuggingFace Demo

An interactive Gradio demo is available at:  
👉 **[huggingface.co/spaces/YOUR_USERNAME/f1-pit-stop-predictor](https://huggingface.co/spaces/)**

Enter live race telemetry values and get an instant pit stop probability prediction.

---

## 📜 License

MIT License — see [LICENSE](LICENSE) for details.
