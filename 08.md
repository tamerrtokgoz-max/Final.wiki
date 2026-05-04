# 🕺 Motion-S: Hierarchical Text-to-Motion Generation
### Semantic Sign Language Motion Synthesis with SBERT, FAISS, and Cross-Encoders

## 🚀 Project Overview
This project addresses the complex challenge of generating realistic sign language motion tokens from natural language descriptions. By leveraging a hierarchical approach, the system maps glosses and sentences to high-dimensional motion spaces, ensuring both semantic accuracy and temporal consistency in sign language synthesis.

**Key Achievements:**
- Developed a **Hybrid Retrieval Pipeline** (Dense + Sparse) using SBERT and TF-IDF.
- Implemented a **Bi-Encoder & Cross-Encoder** architecture for high-precision motion matching.
- Optimized motion token recovery through a **Hierarchical Reconstruction** strategy (Base + Residual layers).

---

## 🛠️ Tech Stack
- **NLP Models:** Sentence-Transformers (`all-mpnet-base-v2`), Cross-Encoders (`ms-marco-MiniLM-L-6-v2`)
- **Vector Database:** FAISS (Facebook AI Similarity Search)
- **Feature Extraction:** TF-IDF Vectorizer, Scikit-learn
- **Data Handling:** Pandas, NumPy, Pathlib
- **Optimization:** Cosine Similarity Matching & Reranking

---

## 🧠 Methodology & Workflow



### 1. Hierarchical Text Processing
Sign language consists of both "Glosses" (grammatical markers) and "Sentences" (meaning). To capture this, I implemented a custom weighting strategy:
- **Gloss Augmentation:** Glosses are weighted higher during encoding to preserve sign-specific semantics.
- **Text Normalization:** Advanced regex-based cleaning to handle specialized linguistic tokens.

### 2. Dual-Stage Retrieval System
To find the most accurate motion for a given text, the system uses a two-step process:
* **Step 1 (Bi-Encoder Retrieval):** FAISS index performs a fast "nearest neighbor" search in a latent vector space to find the top 50 candidates.
* **Step 2 (Cross-Encoder Reranking):** Each candidate is paired with the query and passed through a Cross-Encoder to calculate a granular interaction score, significantly reducing "semantic drift."

### 3. Motion Token Recovery
Unlike standard classification, this project reconstructs motion:
- **Token Layers:** Synchronized recovery of `base_tokens` and 5 levels of `residual` tokens.
- **Temporal Enforcement:** Ensures all motion layers are length-consistent for smooth synthesis.

---

## 📊 Competition Performance
- **Matching Strategy:** Hybrid Scoring (0.8 SBERT + 0.2 TF-IDF)
- **Retrieval Metric:** Cosine Similarity with Normalized Embeddings
- **Outcome:** Highly robust motion generation that adapts to rare sign sequences.

---

## 🔗 Project Links
- **Kaggle Notebook:** https://www.kaggle.com/code/tamertokgz/motion-s-mpnet-minilm/
- *Hugging Face:** https://huggingface.co/spaces/TamerTokgoz/MotionS

---

## 📁 Repository Structure
```text
├── motion-s-pipeline.ipynb  # Main training and inference pipeline
├── requirements.txt         # Project dependencies
├── scripts/                 # Utility scripts for text cleaning
└── README.md                # Project documentation