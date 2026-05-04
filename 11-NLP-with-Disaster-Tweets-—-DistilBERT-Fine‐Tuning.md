# 🌪️ NLP with Disaster Tweets — DistilBERT Fine-Tuning
### An End-to-End NLP Project: From Kaggle Competition to Live Deployment

## 🚀 Project Overview
This project tackles the **Kaggle NLP Getting Started** competition: building a machine learning model
that predicts which tweets are about **real disasters** and which ones aren't.
A dataset of ~10,000 hand-classified tweets is used to fine-tune a state-of-the-art transformer model.

**Key Achievements:**
- Fine-tuned **DistilBERT** (40% smaller than BERT, 60% faster, retains 97% performance).
- Built a custom **tweet preprocessing pipeline** (URL/mention/hashtag cleaning + keyword enrichment).
- Implemented **EarlyStopping**, **ReduceLROnPlateau**, and **ModelCheckpoint** for robust training.
- Deployed a live interactive demo on **Hugging Face Spaces** with a Gradio interface.

---

## 🛠️ Tech Stack
- **Framework:** TensorFlow / Keras 3 (multi-backend)
- **NLP Library:** Keras NLP
- **Architecture:** DistilBERT Base Uncased
- **Deployment:** Gradio, Hugging Face Spaces
- **Language:** Python 3.10

---

## 🧠 Methodology & Workflow

### 1. Data Exploration (EDA)
- Analyzed class distribution (≈57% Not Disaster / 43% Disaster — slightly imbalanced).
- Visualized tweet length distributions across both classes.
- Identified missing keyword and location fields.

### 2. Text Preprocessing
A custom `clean_tweet()` pipeline was built to handle real-world tweet noise:
- **URL removal** (`http://...`, `www....`)
- **Mention removal** (`@username`)
- **Hashtag normalization** (`#earthquake` → `earthquake`)
- **HTML entity decoding** (`&amp;` → `&`)
- **Keyword enrichment** — when a keyword label is available, it is prepended to the tweet text to provide extra semantic context to the model.

### 3. Model Architecture — DistilBERT
- **DistilBERT** was chosen for its optimal balance of speed and accuracy.
- Loaded via `keras_nlp.models.DistilBertClassifier.from_preset()` with a binary classification head.
- Sequence length capped at **160 tokens** (covers >99% of tweets).
- **Mixed precision** (`float16`) enabled for faster GPU training.

### 4. Training Strategy
- **Optimizer:** Adam with learning rate `2e-5`
- **Loss:** Sparse Categorical Crossentropy (from logits)
- **EarlyStopping:** Monitors `val_accuracy`, patience = 2, restores best weights
- **ReduceLROnPlateau:** Halves learning rate on `val_loss` plateau
- **ModelCheckpoint:** Saves best model checkpoint automatically

---

## 📊 Results

| Metric | Score |
|--------|-------|
| Validation Accuracy | ~83–85% |
| F1-Score (Disaster) | ~82% |
| F1-Score (Not Disaster) | ~85% |
| Kaggle Public Score | *[Kaggle score buraya]* |

> Metrics are approximate and depend on the random seed and hardware. EarlyStopping ensures the best checkpoint is always saved.

---

## 📁 Repository Structure
```text
├── app.py                          # Gradio deployment script (HF Spaces)
├── requirements.txt                # Dependencies for HF Spaces
├── nlp-disaster-tweets-improved.ipynb  # Main training notebook (v2)
├── distilbert_disaster.keras       # Saved model weights (after training)
├── model_config.json               # Preset and label metadata
├── training_log.csv                # Per-epoch metrics log
└── README.md                       # Project documentation
```

---

## 🔗 Project Links
- **Kaggle Notebook:** *[Link to your Kaggle Notebook]*
- **Live Demo (Hugging Face):** *[Link to your HF Space]*

---

## 🚀 How to Run Locally

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Place your trained model file
# distilbert_disaster.keras → project root

# 3. Launch the app
python app.py
# → Open http://localhost:7860
```

---

## 💡 Key Improvements Over Baseline (v1 → v2)

| Feature | v1 (Baseline) | v2 (This Project) |
|---------|--------------|-------------------|
| Keras version | `keras_core` (deprecated) | `keras 3.3` (stable) |
| Epochs | 2 (fixed) | Up to 6 + EarlyStopping |
| Text cleaning | None | URL / mention / hashtag pipeline |
| Keyword feature | Ignored | Prepended to tweet text |
| LR schedule | Fixed `1e-5` | ReduceLROnPlateau |
| Model saving | None | `.keras` + SavedModel |
| Metrics | Accuracy only | F1 / Precision / Recall + CM |
| Deployment | None | Gradio on HF Spaces |

---

## 📚 References
- [DistilBERT Paper — Sanh et al., 2019](https://arxiv.org/abs/1910.01108)
- [Keras NLP Documentation](https://keras.io/keras_nlp/)
- [Kaggle Competition: NLP with Disaster Tweets](https://www.kaggle.com/c/nlp-getting-started)
