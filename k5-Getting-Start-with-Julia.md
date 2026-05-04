# 🔢 SVHN Digit Recognition with Deep Learning
### An End-to-End Vision Project: From Kaggle Competition to Live Deployment

## 🚀 Project Overview
This project focuses on identifying house numbers from Google Street View images using the **Street View House Numbers (SVHN)** dataset. The goal was to build a robust deep learning pipeline that handles real-world variability in digit appearances.

**Key Achievements:**
- Developed a high-accuracy **Ensemble Model** combining MobileNetV2 and ResNet50.
- Implemented **Transfer Learning** and **Fine-Tuning** strategies.
- Deployed a live interactive demo on **Hugging Face Spaces**.

---

## 🛠️ Tech Stack
- **Framework:** TensorFlow / Keras
- **Architectures:** MobileNetV2, ResNet50
- **Optimization:** Optuna, Adam Optimizer, Learning Rate Schedulers
- **Deployment:** Streamlit, Hugging Face Spaces
- **Language:** Python

---

## 🧠 Methodology & Workflow

### 1. Data Preprocessing & Augmentation
To prevent overfitting and improve generalization, I utilized `ImageDataGenerator` for:
- Random rotations and zooms.
- Width and height shifts.
- Normalization (scaling pixels to [0, 1]).

### 2. Model Architecture (The Ensemble Approach)
I leveraged an ensemble of two state-of-the-art architectures:
* **MobileNetV2:** Chosen for its efficiency and speed in mobile-friendly applications.
* **ResNet50:** Chosen for its deep residual mapping capabilities to capture complex features.

### 3. Training Strategy
- **Stage 1 (Transfer Learning):** Frozen base layers with ImageNet weights to train the custom top-level classifier.
- **Stage 2 (Fine-Tuning):** Unfrozen top layers with a very low learning rate ($10^{-5}$) to specialize the model on SVHN digits.

---

## 📊 Results
- **Final Validation Accuracy:** [% Buraya Kaggle Skorunu Yaz]
- **Loss Function:** Categorical Crossentropy
- **Monitoring:** EarlyStopping was used to restore the best model weights.

---

## 🔗 Project Links
- **Kaggle Notebook:** [Link to your Kaggle Notebook]
- **Live Demo (Hugging Face):** [Link to your HF Space]

---

## 📁 Repository Structure
```text
├── app.py                # Streamlit deployment script
├── requirements.txt      # Dependencies for HF Spaces
├── models/               # Saved .keras / .h5 files
├── notebooks/            # Original Kaggle research notebooks
└── README.md             # Project documentation