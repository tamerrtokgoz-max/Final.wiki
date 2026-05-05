# 🏆 LMSYS Chatbot Arena — Human Preference Classification
### An End-to-End LLM Ensemble Pipeline: From Kaggle Competition to Hugging Face Deployment

## 🚀 Project Overview

This project tackles the **LMSYS Chatbot Arena Human Preference** competition on Kaggle.
Given a conversation prompt and two LLM-generated responses (Response A and Response B),
the goal is to predict which response a **human judge** would prefer — or declare a tie.

**Key Achievements:**
- Built a production-grade **Ensemble Model** combining **Gemma-2-9b** and **Llama-3-8b**.
- Implemented **Pipeline Parallelism** across two GPUs for efficient large-model inference.
- Used **ShardedMaxTokensCollator** to maximize GPU utilisation during batching.
- Deployed an interactive live demo on **Hugging Face Spaces** with a Gradio UI.

---

## 🛠️ Tech Stack

| Area | Tools |
|---|---|
| **Frameworks** | PyTorch, HuggingFace Transformers, Accelerate |
| **Models** | Gemma-2-9b, Llama-3-8b (fine-tuned checkpoints) |
| **Data Format** | CSV → Parquet (via PyArrow) |
| **Inference** | Pipeline Parallelism (2× GPU), `torch.inference_mode` |
| **Deployment** | Gradio, Hugging Face Spaces |
| **Language** | Python 3.10+ |

---

## 🧠 Methodology & Workflow

### 1. Data Preparation
Raw test data is loaded from CSV and converted to **Parquet** format for faster I/O and
compatibility with the custom `LMSYSDataset` loader.

### 2. Text Processing
A custom `ProcessorPAB` (Prompt–A–B) tokenizer wraps each sample in a structured template:
```
<|system|> … <|user|> … <|response_a|> … <|response_b|> <|judge|>
```
`support_system_role` is enabled only for Llama, reflecting each model's chat template.

### 3. Batching Strategy
`ShardedMaxTokensCollator` dynamically groups samples into micro-batches that respect a
hard token budget (`max_tokens=8192`), avoiding OOM errors on variable-length inputs.

### 4. Pipeline Parallelism (2× GPU)
Transformer layers are split evenly across two GPUs:
- **GPU 0:** Embeddings + first half of layers
- **GPU 1:** Second half of layers + LayerNorm + classification head

This enables inference on 9B-parameter models without model quantisation.

### 5. Inference Loop
Each micro-batch passes through both GPU stages sequentially. The last non-padding token
per sequence is pooled as the sequence representation, then fed to the 3-class head.
`F.softmax` converts logits to calibrated probabilities.

### 6. Weighted Ensemble
Final predictions combine both models' output probabilities:
```
final_probs = 0.55 × prob_gemma + 0.45 × prob_llama
```
Weights were tuned on local cross-validation to maximise log-loss.

### 7. Submission
A `submission.csv` is produced with columns `id`, `winner_model_a`, `winner_model_b`,
`winner_tie` — directly compatible with the Kaggle competition format.

---

## 📊 Results

| Model | Log-Loss (CV) |
|---|---|
| Gemma-2-9b (solo) | TBD |
| Llama-3-8b (solo) | TBD |
| **Ensemble (55/45)** | **TBD** |

> _Fill in your Kaggle leaderboard scores here._

---

## 🖥️ Hugging Face Spaces Demo

An interactive Gradio app lets you enter any prompt + two responses and see the predicted
winner in real time.

**[▶ Live Demo on Hugging Face](https://huggingface.co/spaces/YOUR_USERNAME/lmsys-preference)**

---

## 📁 Repository Structure

```text
├── app.py                         # Gradio demo for HF Spaces
├── requirements.txt               # Python dependencies
├── llm_preference_classification.ipynb  # Full training & inference notebook
└── README.md                      # Project documentation
```

---

## 🔧 Running Locally

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/lmsys-preference
cd lmsys-preference

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the Gradio demo
python app.py
```

---

## 📌 Key Implementation Notes

- **Memory management:** `del model; gc.collect(); torch.cuda.empty_cache()` is called after
  each model's inference pass to free VRAM before loading the next model.
- **Reproducibility:** All random seeds are controlled via PyTorch defaults.
- **Graceful degradation:** The Gradio app runs in *demo mode* (random predictions) if no
  model checkpoint is available, allowing UI testing without a GPU.

---

## 📄 License

MIT
