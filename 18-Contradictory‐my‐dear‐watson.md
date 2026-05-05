# 🔍 Multilingual NLI — Contradictory, My Dear Watson
### End-to-End NLP Project: From Kaggle Competition to Live Hugging Face Deployment

## 🚀 Project Overview
This project tackles **Natural Language Inference (NLI)** — determining whether a *hypothesis* is entailed by, neutral to, or contradicted by a *premise* — using the **Contradictory, My Dear Watson** Kaggle competition dataset.

The challenge spans **fifteen different languages**, demanding a truly multilingual approach rather than English-only models.

**Key Achievements:**
- Fine-tuned **XLM-RoBERTa** (`xlm_roberta_base_multi`) for 3-class multilingual NLI.
- Applied **cosine decay LR scheduling with linear warm-up** for stable training.
- Used **label smoothing** to reduce model overconfidence on ambiguous samples.
- Conducted **per-language accuracy breakdown** to identify weaker language pairs.
- Deployed a fully interactive demo on **Hugging Face Spaces** (Streamlit).

---

## 🛠️ Tech Stack
| Category       | Tools / Libraries                           |
|----------------|---------------------------------------------|
| **Framework**  | TensorFlow 2.x / Keras                      |
| **NLP Model**  | XLM-RoBERTa via KerasNLP                    |
| **Scheduling** | Cosine Decay with Warm-Up (Keras built-in)  |
| **Deployment** | Streamlit, Hugging Face Spaces              |
| **Analysis**   | Pandas, Seaborn, Matplotlib                 |
| **Language**   | Python 3.10+                                |

---

## 🧠 Methodology & Workflow

### 1. Data Exploration
- Visualized **label distribution** (balanced: ~33% each class).
- Visualized **language distribution** across 15 languages.
- Analyzed **premise and hypothesis character lengths** for tokenization planning.

### 2. Model: XLM-RoBERTa
**Why XLM-RoBERTa over BERT?**
- Standard BERT is pretrained on English text only.
- XLM-RoBERTa is pretrained on 100 languages with a unified vocabulary — a natural fit for this 15-language competition.

Architecture flow:
```
[Premise] + [SEP] + [Hypothesis]  →  XLM-RoBERTa Encoder  →  Dense(3)  →  Softmax
```

### 3. Training Strategy
- **Optimizer:** Adam with cosine decay and 100-step linear warm-up.
- **Loss:** Categorical Crossentropy with `label_smoothing=0.1`.
- **Callbacks:** EarlyStopping (patience=2), ModelCheckpoint (best val_accuracy), ReduceLROnPlateau.
- **Batch size:** Scaled with number of hardware replicas for TPU/multi-GPU compatibility.

### 4. Evaluation
Beyond overall accuracy, per-language accuracy was computed on the validation split to surface languages where the model underperforms.

---

## 📊 Results

| Metric               | Value           |
|----------------------|-----------------|
| Validation Accuracy  | *(see Kaggle)*  |
| Loss Function        | Cat. Crossentropy + Label Smoothing 0.1 |
| Best Epoch           | Early-stopped    |
| Languages Covered    | 15              |

> 📌 Update the validation accuracy cell in the notebook after your run.

---

## 🖥️ Hugging Face Demo

The Streamlit app (`app.py`) accepts any premise + hypothesis pair in any of the 15 supported languages and returns:
- **Predicted label** (Entailment / Neutral / Contradiction)
- **Confidence scores** for all three classes

**Supported languages:** English, French, Spanish, German, Turkish, Arabic, Bulgarian, Chinese, Greek, Hindi, Russian, Swahili, Thai, Urdu, Vietnamese

---

## 🔗 Project Links
- **Kaggle Notebook:** *(add your link here)*
- **Live Demo (Hugging Face):** *(add your HF Space link here)*

---

## 📁 Repository Structure
```
├── app.py                              # Streamlit app for HuggingFace Spaces
├── requirements.txt                    # Python dependencies
├── xlm_roberta_nli.keras               # Saved model weights (upload separately)
├── notebooks/
│   └── contradictory-dearwatson-improved.ipynb  # Cleaned, fixed Kaggle notebook
└── README.md
```

---

## ▶️ Run Locally

```bash
git clone https://github.com/your-username/contradictory-nli
cd contradictory-nli
pip install -r requirements.txt
streamlit run app.py
```

> **Note:** Place `xlm_roberta_nli.keras` in the project root before launching. Without it the app runs in demo mode (random weights).

---

## 📚 References
- [XLM-RoBERTa Paper](https://arxiv.org/abs/1911.02116) — Conneau et al., 2019
- [KerasNLP Documentation](https://keras.io/keras_nlp/)
- [Contradictory, My Dear Watson — Kaggle](https://www.kaggle.com/c/contradictory-my-dear-watson)
- [BERT Paper](https://arxiv.org/abs/1810.04805) — Devlin et al., 2018
