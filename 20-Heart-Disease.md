# ❤️ Heart Disease Risk Predictor
### Kaggle Playground S6E2 · Ensemble ML Pipeline → Hugging Face Canlı Demo

## 🚀 Proje Özeti

Bu proje, **Kaggle Playground Series Season 6 Episode 2** yarışması için geliştirilmiş
uçtan uca bir makine öğrenmesi pipeline'ıdır. Klinik verilerden kalp hastalığı varlığını
tahmin eden model, gerçek dünya kullanımı için **Hugging Face Spaces**'te yayımlanmıştır.

**Öne Çıkanlar:**
- 🏆 **XGBoost + LightGBM + Logistic Regression Ensemble** ile yüksek AUC skoru
- 🔬 Klinik açıdan anlamlı **Feature Engineering** (HR rezervi, risk oranları, binning)
- 📊 **5-Fold Stratified Cross-Validation** ile güvenilir performans ölçümü
- 🌐 **Streamlit** tabanlı interaktif web uygulaması

---

## 🛠️ Teknoloji Yığını

| Katman | Araç |
|--------|------|
| Dil | Python 3.10 |
| ML Framework | scikit-learn, XGBoost, LightGBM |
| Veri İşleme | pandas, NumPy |
| Görselleştirme | matplotlib, seaborn |
| Deployment | Streamlit, Hugging Face Spaces |
| Model Depolama | joblib |

---

## 🧠 Metodoloji

### 1. Keşifsel Veri Analizi (EDA)
- Hedef değişken sınıf dengesi incelendi
- Sayısal ve kategorik değişkenler için hastalık oranları görselleştirildi
- Korelasyon matrisi ile özellikler arası ilişkiler belirlendi

### 2. Özellik Mühendisliği
Klinik bilgiye dayalı türetilmiş özellikler:

```python
df['age_hr_ratio']  = df['Age'] / df['Max HR']       # Yaş/Kalp Hızı oranı
df['bp_chol_ratio'] = df['BP']  / df['Cholesterol']  # Kan basıncı/Kolesterol
df['hr_reserve']    = 220 - df['Age'] - df['Max HR'] # Tahmini HR rezervi
```

Ek olarak: **quantile binning**, **equal-width binning** ve **basamak özellikleri**.

### 3. Model Mimarisi

**Ağırlıklı Soft-Voting Ensemble:**

```
Ensemble = 0.45 × XGBoost + 0.45 × LightGBM + 0.10 × Logistic Regression
```

| Model | Hiperparametre | Açıklama |
|-------|---------------|----------|
| XGBoost | `n_est=500, lr=0.05, max_depth=5` | Gradient boosting, erken durdurma |
| LightGBM | `n_est=500, lr=0.05, num_leaves=40` | Hızlı gradient boosting |
| Logistic Reg. | `C=0.5, max_iter=2000` | Düzenleyici temel model |

### 4. Değerlendirme Stratejisi
- **5-Fold Stratified K-Fold Cross-Validation**
- Metrik: **ROC-AUC** (yarışma metriği)
- Out-of-Fold (OOF) tahminleri ile gerçekçi performans ölçümü

---

## 📊 Sonuçlar

| Model | OOF AUC |
|-------|---------|
| XGBoost | *Kaggle skorunuzu girin* |
| LightGBM | *Kaggle skorunuzu girin* |
| Ensemble | *Kaggle skorunuzu girin* |

---

## 📁 Repo Yapısı

```text
├── heart-disease-improved.ipynb   # Geliştirilmiş Kaggle notebook
├── app.py                         # Streamlit HF Spaces uygulaması
├── requirements.txt               # Bağımlılıklar
├── model_artifacts/               # Kaydedilmiş modeller (notebook çalıştırıldıktan sonra)
│   ├── xgb_model.pkl
│   ├── lgbm_model.pkl
│   ├── lr_model.pkl
│   ├── label_encoders.pkl
│   ├── feature_columns.json
│   └── ensemble_weights.json
└── README.md
```

---

## 🚀 Hugging Face Spaces Kurulum Talimatları

### Adım 1 — Modelleri Eğit
Kaggle'da notebook'un son hücresini (`## 10. Hugging Face İçin Model Kaydetme`) çalıştır.
`model_artifacts/` klasörünü indir.

### Adım 2 — Spaces Oluştur
1. [Hugging Face Spaces](https://huggingface.co/spaces) → **"Create new Space"**
2. **SDK:** Streamlit seçin
3. Aşağıdaki dosyaları yükleyin:

```
app.py
requirements.txt
model_artifacts/  (klasörün tamamı)
```

### Adım 3 — Yayımla
Dosyalar yüklendikten birkaç dakika içinde uygulama otomatik başlar.

---

## 🔗 Bağlantılar

- 📓 **Kaggle Notebook:** [Linki buraya ekle]
- 🌐 **Live Demo (Hugging Face):** [Linki buraya ekle]

---

## ⚠️ Sorumluluk Reddi

Bu proje yalnızca **eğitim ve araştırma amaçlıdır**.
Klinik karar verme için kullanılmamalı; tıbbi tavsiye için bir uzmana danışılmalıdır.
