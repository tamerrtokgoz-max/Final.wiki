# 🐦 BirdCLEF 2026 — Kuş Türü Tanıma
### Ses Sinyalinden Türkçe Kuş Tespiti: Kaggle'dan Canlı Demo'ya Uçtan Uca Pipeline

## 🚀 Proje Özeti

Bu proje, **BirdCLEF 2026** Kaggle yarışması kapsamında çevresel ses kayıtlarından kuş türlerini tespit etmeye odaklanmaktadır. Gerçek dünya ses kayıtları; arka plan gürültüsü, örtüşen sesler ve değişken kayıt kalitesi gibi zorluklar içerdiğinden, modelin bu koşullar altında sağlam çalışması için kapsamlı bir pipeline tasarlanmıştır.

**Temel Başarılar:**
- **5-Fold Cross-Validation** ile güvenilir model değerlendirmesi.
- **Mixed Precision Training (AMP)** ile %40'a varan eğitim hızlanması.
- **SpecAugment + Mixup** augmentation ile overfitting'in önüne geçilmesi.
- **ROC-AUC** metriği entegrasyonu — yarışmanın asıl değerlendirme kriteri.
- **Sliding Window + Flip TTA** ile test zamanı tahmin iyileştirmesi.
- **Gradio** tabanlı canlı demo **Hugging Face Spaces** üzerinde yayında.

---

## 🛠️ Teknoloji Yığını

- **Framework:** PyTorch 2.x / timm
- **Mimari:** EfficientNet-B2 (özelleştirilmiş sınıflandırma başı)
- **Ses İşleme:** librosa (Mel-Spectrogram, N_FFT=1024, HOP=512)
- **Optimizasyon:** AdamW, SequentialLR (Warmup + CosineAnnealing)
- **Augmentation:** SpecAugment (frekans & zaman maskeleme), Mixup (α=0.4)
- **Deploy:** Gradio, Hugging Face Spaces
- **Dil:** Python 3.10

---

## 🧠 Metodoloji & İş Akışı

### 1. Ses Ön İşleme & Mel-Spectrogram

Tüm ses dosyaları (`SR=32000`, `DURATION=5s`) merkezi bir `audio_to_mel()` fonksiyonundan geçirilir:
- 5 saniyelik sabit uzunluğa pad/crop işlemi.
- `n_fft=1024`, `hop_length=512`, `n_mels=128`, `fmin=20Hz`, `fmax=16kHz`.
- Power-to-dB dönüşümü ve instance normalizasyon (`(x - mean) / std`).

### 2. Veri Artırma

Overfitting'e karşı iki katmanlı augmentation stratejisi:
- **Rastgele Başlangıç Noktası:** Eğitimde ses dosyasının rastgele bir noktasından 5 saniye örneklenir.
- **SpecAugment:** Frekans maskesi (`FREQ_MASK=30`) ve zaman maskesi (`TIME_MASK=40`) uygulanır.
- **Mixup (α=0.4):** İki örnek arası enterpolasyon ile karar sınırları yumuşatılır.

### 3. Model Mimarisi

`timm` kütüphanesinden alınan **EfficientNet-B2**, tek kanallı mel-spectrogram girişi (`in_chans=1`) için yapılandırılmıştır. Özellik vektörü özel bir sınıflandırma başından geçirilir:

```
EfficientNet-B2 (backbone, frozen → unfreeze)
        ↓
  Linear(feat_dim → 512)
  BatchNorm1D + Dropout(0.3) + GELU
        ↓
  Linear(512 → num_classes)
```

### 4. Eğitim Stratejisi

| Parametre | Değer |
|-----------|-------|
| Fold sayısı | 5 (Stratified K-Fold) |
| Epoch | 20 |
| Optimizer | AdamW (lr=1e-3, wd=1e-4) |
| LR Scheduler | Warmup (2 epoch) + CosineAnnealing |
| Loss | CrossEntropy (label_smoothing=0.05) |
| Precision | AMP (float16) |
| Gradient Clipping | max_norm=5.0 |

### 5. Test Zamanı Artırma (TTA)

- **Sliding Window:** Uzun kayıtlar %50 örtüşme ile 5 saniyelik pencerelere bölünür.
- **Flip TTA:** Zaman ekseni çevrilmiş versiyon ayrıca modelden geçirilir.
- Tüm pencere ve TTA tahminleri ortalaması alınarak nihai sonuç elde edilir.

---

## 📊 Sonuçlar

| Metrik | Değer |
|--------|-------|
| Değerlendirme Metriği | ROC-AUC (Macro OvR) |
| CV Ortalama AUC | [Kaggle sonucu buraya ekle] |
| Loss Fonksiyonu | CrossEntropy (label smoothing) |

---

## 🗂️ Repo Yapısı

```text
├── app.py                     # Gradio demo (HF Spaces giriş noktası)
├── requirements.txt           # HF Spaces bağımlılıkları
├── bird-2026-improved.ipynb   # Geliştirilmiş Kaggle notebook
├── model.pth                  # En iyi fold model ağırlıkları
├── label2id.json              # Etiket → index eşlemesi
├── id2label.json              # Index → etiket eşlemesi
├── config.json                # Eğitim hiperparametreleri
└── examples/                  # Demo için örnek ses dosyaları
```

---

## 🔗 Proje Linkleri

- **Kaggle Notebook:** [Kaggle notebook linki]
- **Canlı Demo (Hugging Face):** [HF Space linki]
