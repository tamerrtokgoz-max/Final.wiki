# 🌸 Flower Classification with Swin Transformer

104 farklı çiçek türünü sınıflandıran derin öğrenme projesi. Kaggle'ın **TPU Getting Started** yarışması veri seti üzerinde, **Swin Large Transformer** mimarisi ve PyTorch ile geliştirilmiştir.

---

## 📌 Proje Özeti

| Özellik | Detay |
|---|---|
| **Model** | `swin_large_patch4_window12_384` (timm) |
| **Veri Seti** | [TPU Getting Started – Flower Classification](https://www.kaggle.com/competitions/tpu-getting-started) |
| **Sınıf Sayısı** | 104 çiçek türü |
| **Görüntü Boyutu** | 384 × 384 |
| **Eğitim Formatı** | TFRecord (JPEG) |
| **Mixed Precision** | ✅ (AMP – `torch.amp`) |
| **Çoklu GPU** | ✅ (`nn.DataParallel`) |

---

## 🗂️ Dosya Yapısı

```
├── flower-classification.ipynb   # Ana notebook
├── README.md                     # Bu dosya
└── submission.csv                # Kaggle submission (eğitim sonrası oluşur)
```

---

## ⚙️ Kurulum

```bash
pip install torch torchvision timm scikit-learn tqdm pillow pandas matplotlib
pip install tfrecord
```

> **Not:** Bu notebook Kaggle ortamı için tasarlanmıştır. Veri seti yolları `/kaggle/input/tpu-getting-started/` olarak ayarlanmıştır.

---

## 🧠 Model Mimarisi

- **Backbone:** Swin Large Transformer – 384×384 giriş boyutuna optimize edilmiş
- **Sınıflandırıcı:** `timm` kütüphanesi ile otomatik oluşturulan linear head (104 sınıf)
- **Dropout:** `drop_rate=0.214`, `drop_path_rate=0.118` (overfitting'e karşı)

---

## 🔄 Eğitim Detayları

| Parametre | Değer |
|---|---|
| Epoch | 10 |
| Batch Size | 16 (train), 64 (val/test) |
| Optimizer | AdamW (`lr=3e-4`, `weight_decay=1e-5`) |
| Scheduler | CosineAnnealingLR (`eta_min=1e-6`) |
| Gradient Clipping | 1.0 |

### Veri Artırma (Augmentation)

Eğitim sırasında aşağıdaki augmentation'lar uygulanır:

- `RandomResizedCrop` (scale 0.7–1.0)
- `RandomHorizontalFlip` (p=0.618) ve `RandomVerticalFlip` (p=0.314)
- `ColorJitter` (brightness, contrast, saturation, hue)
- `RandomRotation` (±20°)
- `RandomErasing` (p=0.2)
- ImageNet normalizasyonu

---

## 📊 Değerlendirme Metrikleri

Eğitim sonrası validation seti üzerinde hesaplanan metrikler:

- **Accuracy**
- **Macro F1 Score**
- **Macro Precision & Recall**
- **Confusion Matrix** (normalize edilmiş)

## 📦 Kullanılan Kütüphaneler

- [PyTorch](https://pytorch.org/) – Derin öğrenme framework'ü
- [timm](https://github.com/huggingface/pytorch-image-models) – Swin Transformer modeli
- [tfrecord](https://github.com/vahidk/tfrecord) – TFRecord dosyalarını okumak için
- [scikit-learn](https://scikit-learn.org/) – F1, precision, recall, confusion matrix
- [Pillow](https://python-pillow.org/), [NumPy](https://numpy.org/), [pandas](https://pandas.pydata.org/), [matplotlib](https://matplotlib.org/)

---

## 📄 Lisans

MIT License
