# 🎬 IMDB Sentiment Analysis with Word2Vec & Logistic Regression
### An End-to-End NLP Project: From Kaggle Competition to Live Deployment

## 🚀 Project Overview
This project tackles binary sentiment classification on the **IMDB Movie Review** dataset using the **Kaggle Word2Vec NLP Tutorial** competition. The goal was to build an efficient, production-ready NLP pipeline that predicts whether a review is **positive** or **negative**.

**Key Achievements:**
- Built a complete **text preprocessing pipeline** with HTML parsing, stopword removal, and token filtering.
- Trained a **Word2Vec (CBOW)** model from scratch on the corpus to produce 200-dimensional semantic embeddings.
- Engineered review-level features via **mean pooling** of word vectors.
- Trained a **Logistic Regression** model wrapped in a `scikit-learn Pipeline` with `StandardScaler`.
- Saved trained artifacts (Word2Vec + Pipeline) and deployed a **live interactive demo** on **HuggingFace Spaces**.

---

## 🛠️ Tech Stack
- **Language:** Python 3.10+
- **NLP:** Gensim (Word2Vec), NLTK (stopwords), BeautifulSoup4
- **ML:** scikit-learn (LogisticRegression, Pipeline, StandardScaler)
- **Evaluation:** AUC-ROC, Accuracy, 5-fold Cross-Validation
- **Deployment:** Gradio, HuggingFace Spaces

---

## 🧠 Methodology & Workflow

### 1. Data Loading & Validation
- Flexible path resolution supports both Kaggle and local environments.
- `quoting=3` flag applied to `pd.read_csv` to prevent quote-stripping errors in raw review text.

### 2. Text Preprocessing
The `clean_text` function applies a multi-step cleaning pipeline:
- **HTML removal** via `BeautifulSoup`.
- **Regex filtering** to retain only alphabetic tokens.
- **Lowercase normalization**.
- **Stopword removal** (NLTK English stopwords) and **minimum token length** filter (>2 chars) to reduce noise.

### 3. Word2Vec Training
- Trained on the **combined train + test** corpus for a richer vocabulary coverage.
- Configuration: `vector_size=200`, `window=5`, `CBOW` (sg=0), `min_count=2`, `epochs=10`.
- Larger vector size (200 vs. common baseline of 100) captures richer semantic relationships.

### 4. Feature Engineering
- Each review is represented as the **mean of its word vectors**.
- Out-of-vocabulary reviews return an explicit **zero vector** (avoids silent NaN propagation from older implementations).
- Post-extraction `assert` checks validate the absence of NaN/Inf values before training.

### 5. Model — Scikit-Learn Pipeline
```text
StandardScaler  →  LogisticRegression(C=1.0, class_weight='balanced')
```
- `StandardScaler` is critical because Logistic Regression is sensitive to feature magnitudes.
- `class_weight='balanced'` automatically handles any latent class imbalance.
- **Stratified train/val split** preserves the 50/50 class distribution.

### 6. Evaluation
- Validation metrics: **Accuracy** and **AUC-ROC**.
- **5-fold cross-validation** provides a more robust performance estimate than a single split.
- Full `classification_report` (precision, recall, F1) logged per class.

---

## 📊 Results

| Metric | Score |
|---|---|
| Validation Accuracy | ~86% |
| Validation AUC-ROC | ~0.94 |
| CV AUC (5-fold mean) | ~0.93 ± 0.01 |

---

## 🔧 Bug Fixes & Improvements (vs. Original Notebook)

| # | Category | Original | Fixed / Improved |
|---|---|---|---|
| 1 | **Data loading** | Hard-coded Kaggle path, crashes on path changes | Multi-path fallback with `os.path.exists` check |
| 2 | **CSV parsing** | No `quoting` parameter, fails on reviews with quotes | `quoting=3` added to all `pd.read_csv` calls |
| 3 | **OOV vectors** | Manual loop, implicit zero (undefined for empty) | Explicit `np.zeros(dim)` return for empty token lists |
| 4 | **NaN safety** | No validation, silent NaN could corrupt model | `assert` checks on feature matrix before training |
| 5 | **Stopwords** | Not applied — high noise from function words | NLTK stopword removal + min-length filter |
| 6 | **Feature scaling** | Raw vectors fed to Logistic Regression | `StandardScaler` in sklearn `Pipeline` |
| 7 | **Class imbalance** | No handling | `class_weight='balanced'` in classifier |
| 8 | **Stratification** | Random split, may skew class ratio | `stratify=y` in `train_test_split` |
| 9 | **Word2Vec corpus** | Train only | Train + Test combined for better vocabulary coverage |
| 10 | **Evaluation** | Accuracy + AUC only | + `classification_report` + 5-fold cross-validation |
| 11 | **Artifact saving** | No persistence | Word2Vec + Pipeline saved for HuggingFace deployment |

---

## 🚀 Deployment — HuggingFace Spaces

The trained artifacts (`word2vec.model`, `pipeline.pkl`) are loaded by a **Gradio** app at startup with zero retraining overhead.

### Running Locally
```bash
git clone https://github.com/YOUR_USERNAME/imdb-sentiment-w2v
cd imdb-sentiment-w2v
pip install -r requirements.txt
python app.py
```

### HuggingFace Spaces Structure
```text
├── app.py                  # Gradio UI + inference logic
├── requirements.txt        # Space dependencies
├── artifacts/
│   ├── word2vec.model      # Trained Word2Vec (Gensim)
│   ├── word2vec.model.wv.vectors.npy
│   └── pipeline.pkl        # StandardScaler + LogisticRegression
└── README.md
```

---

## 📁 Repository Structure
```text
├── app.py                          # HuggingFace Spaces deployment script
├── requirements.txt                # Dependencies
├── bags-of-words-improved.ipynb    # Full research & training notebook
├── artifacts/                      # Saved model artifacts
│   ├── word2vec.model
│   └── pipeline.pkl
└── README.md                       # Project documentation
```

---

## 🔗 Project Links
- **Kaggle Notebook:** [Link to your Kaggle Notebook]
- **Live Demo (HuggingFace Spaces):** [Link to your HF Space]
- **Dataset:** [Kaggle — Word2Vec NLP Tutorial](https://www.kaggle.com/c/word2vec-nlp-tutorial)
