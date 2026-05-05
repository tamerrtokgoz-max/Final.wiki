# 🎨 Monet Style Transfer with CycleGAN
### An End-to-End Deep Learning Project: From Kaggle Competition to Live Deployment

## 🚀 Project Overview

This project tackles the **Kaggle "I'm Something of a Painter Myself"** competition, which challenges participants to generate Monet-style paintings from ordinary photographs. The goal was to build a full deep learning pipeline — from data ingestion on Kaggle to a live interactive demo on Hugging Face Spaces — using an **unpaired image-to-image translation** approach.

**Key Achievements:**
- Implemented a full **CycleGAN** architecture from scratch in TensorFlow/Keras.
- Trained on the official Kaggle TFRecord dataset with proper augmentation and prefetching.
- Deployed a real-time interactive demo on **Hugging Face Spaces** using Gradio.

---

## 🛠️ Tech Stack

| Category | Tools |
|---|---|
| **Framework** | TensorFlow 2.15 / Keras |
| **Architecture** | CycleGAN (ResNet-9 Generator + PatchGAN Discriminator) |
| **Normalization** | Custom InstanceNormalization layer (no external deps) |
| **Deployment** | Gradio, Hugging Face Spaces |
| **Data Format** | TFRecord (Kaggle competition format) |
| **Language** | Python 3.10 |

---

## 🧠 Methodology & Architecture

### 1. Model Architecture

The project uses a **CycleGAN** — a generative adversarial network designed for unpaired image translation, introduced by Zhu et al. (2017).

**Generator (ResNet-9):**
- Encoder: 3 convolutional layers progressively expanding to 256 channels
- Bottleneck: 9 residual blocks for deep feature transformation
- Decoder: 2 transposed convolution layers restoring spatial resolution
- Output: `tanh` activation producing images in the [-1, 1] range

**Discriminator (PatchGAN):**
- 4-layer convolutional network classifying 70×70 image patches as real or fake
- Uses `LeakyReLU` activations and Instance Normalization
- Outputs a patch-level probability map rather than a single scalar

**Custom `InstanceNormalization` layer** is implemented from scratch to avoid dependency on `tensorflow_addons`, making the model fully portable for Kaggle and Hugging Face deployment.

### 2. Loss Functions

The model is trained with four combined loss components:

- **Adversarial Loss:** Binary cross-entropy from logits (generator vs. discriminator)
- **Cycle-Consistency Loss:** L1 loss ensuring `Photo → Monet → Photo ≈ Photo` (λ = 10)
- **Identity Loss:** Penalizes unnecessary changes when input is already in the target domain (λ = 5)

### 3. Training Strategy

- **Optimizer:** Adam with β₁ = 0.5 (as recommended for GANs)
- **Learning Rate:** 2e-4 for the first half of training, then linearly decayed to 0
- **Augmentation:** Random horizontal flips and subtle Gaussian noise injection
- **Pipeline:** `tf.data.AUTOTUNE` prefetching for GPU throughput optimization

---

## 🔧 Bug Fixes & Improvements Over Original

| Issue | Original | Fixed |
|---|---|---|
| Deprecated API | `tf.data.experimental.AUTOTUNE` | `tf.data.AUTOTUNE` |
| Model saving format | `.h5` (deprecated for subclassed models) | `.keras` + `SavedModel` export |
| Discriminator depth | 3 conv layers | 4 conv layers (standard PatchGAN) |
| `use_bias` | Enabled with Instance Norm | Disabled (correct practice) |
| No `get_config()` | Missing — model not serializable | Added for save/load compatibility |
| No LR decay | Constant learning rate | Linear decay after epoch 12 |
| No data augmentation for photos | Only normalization | Added flip + noise jitter |
| No prefetch | Missing | `dataset.prefetch(AUTOTUNE)` added |
| Inference dataset | Same as training (shuffled) | Separate non-shuffled dataset |

---

## 📁 Repository Structure

```text
├── app.py                        # Gradio app for Hugging Face Spaces
├── requirements.txt              # Pinned dependencies for HF deployment
├── monet-style-improved.ipynb    # Full training notebook (Kaggle-ready)
├── monet_generator.keras         # Saved generator weights (add after training)
└── README.md                     # This file
```

---

## 🚀 Deployment Guide

### Hugging Face Spaces

1. Create a new Space with **Gradio** SDK.
2. Upload `app.py`, `requirements.txt`, and your trained `monet_generator.keras`.
3. The Space will auto-install dependencies and launch the demo.

### Local Run

```bash
pip install -r requirements.txt
# Place monet_generator.keras in the current directory
python app.py
# Open http://localhost:7860
```

---

## 🔗 Project Links

- **Kaggle Competition:** [I'm Something of a Painter Myself](https://www.kaggle.com/competitions/gan-getting-started)
- **Live Demo (Hugging Face):** *[Add your Space URL here]*
- **Kaggle Notebook:** *[Add your Kaggle notebook URL here]*

---

## 📚 References

- Zhu et al. (2017) — *Unpaired Image-to-Image Translation using Cycle-Consistent Adversarial Networks*
- Johnson et al. (2016) — *Perceptual Losses for Real-Time Style Transfer and Super-Resolution*
- Ulyanov et al. (2016) — *Instance Normalization: The Missing Ingredient for Fast Stylization*
