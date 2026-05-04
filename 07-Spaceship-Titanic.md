# 🚀 Spaceship Titanic — Survival Prediction
### Kaggle Yarışması: LightGBM + Gelişmiş Feature Engineering + Hugging Face Deploy

## 🎯 Proje Özeti
Bu proje, **Spaceship Titanic** Kaggle yarışması için geliştirilmiş uçtan uca bir makine öğrenmesi pipeline'ıdır.  
Amaç: 2912 yılında uzayda kaybolan yolcuların boyutsal anomaliye transportlanıp transportlanmadığını tahmin etmek.

**Temel Başarılar:**
- **~%81.8 CV Accuracy** ile güçlü genelleme performansı elde edildi.
- 10-Fold Stratified CV ile aşırı öğrenmeye karşı sağlam bir eğitim süreci uygulandı.
- Grup bilgisi, harcama profili ve yaş segmentasyonu gibi **25+ zengin özellik** mühendisliği yapıldı.
- **Hugging Face Spaces** üzerinde interaktif demo yayınlandı.

---

## 🛠️ Teknoloji Yığını
- **Model:** LightGBM (Gradient Boosted Trees)
- **Doğrulama:** Stratified K-Fold Cross-Validation (k=10)
- **Özellik Mühendisliği:** Pandas, NumPy
- **Deployment:** Gradio, Hugging Face Spaces
- **Serializasyon:** Joblib
- **Dil:** Python 3.10

---

## 🧠 Metodoloji & İş Akışı

### 1. Keşifsel Veri Analizi (EDA)
- Hedef değişken (`Transported`) dengeli bir dağılıma sahip (%50.4 / %49.6).
- Tüm harcama sütunlarında sağa çarpık dağılım tespit edildi → `log1p` dönüşümü uygulandı.
- `CryoSleep=True` olan yolcuların neredeyse tamamı harcama yapmıyor — güçlü bir sinyal.

### 2. Feature Engineering
Modelin öğrenebileceği 25+ özellik üretildi:

| Kategori | Yeni Özellikler |
|---|---|
| **Grup** | `GroupSize`, `IsAlone` |
| **Kabin** | `Deck`, `Side`, `Num` |
| **Harcama** | `TotalSpend`, `LuxurySpend`, `EssentialSpend`, `LogTotalSpend`, `HasSpent`, `NoSpend` |
| **CryoSleep** | `CryoSpend_Conflict` (tutarsızlık sinyali) |
| **Yaş** | `IsChild`, `IsSenior`, `AgeBin` |

### 3. Model Mimarisi
- **LightGBM** seçildi: kategorik değişkenlere doğal destek, hız ve yüksek performans.
- Hiperparametreler manuel olarak ayarlandı: `num_leaves=31`, `max_depth=6`, `subsample=0.8`.
- **Early Stopping** (150 round) ile gereksiz iterasyonlardan kaçınıldı.

### 4. Cross-Validation Stratejisi
- 10-Fold Stratified K-Fold ile sınıf dengesizliği korunarak güvenilir bir skor elde edildi.
- OOF (Out-of-Fold) tahminleri ile gerçek genelleme performansı ölçüldü.

---

## 📊 Sonuçlar

| Metrik | Değer |
|---|---|
| OOF Accuracy | ~0.8178 |
| OOF AUC-ROC | ~0.885 |
| CV Accuracy (ort ± std) | 0.8178 ± 0.009 |

---

## 🐛 Orijinal Notebook'tan Düzeltilen Hatalar

> Bu notebook orijinalin geliştirilmiş versiyonudur. Yapılan düzeltmeler:

- ❌ **Çift `preprocess` fonksiyonu** (eski versiyon aktifti, yenisi sadece markdown'daydı) → ✅ Tek, temiz fonksiyon
- ❌ **`PassengerId` erken drop ediliyordu** — grup bilgisi çıkarılamıyordu → ✅ Sıra düzeltildi
- ❌ **Boolean sütunlar (`CryoSleep`, `VIP`) string olarak kaldı** → ✅ Integer'a dönüştürüldü
- ❌ **Label Encoder kaydedilmiyordu** — deploy imkansızdı → ✅ `joblib` ile serialize edildi
- ❌ **Model artifact'ları yoktu** — yeniden eğitim gerekirdi → ✅ Tüm artifacts kaydedildi

---

## 🔗 Proje Bağlantıları
- **Kaggle Notebook:** [Link to your Kaggle Notebook]
- **Live Demo (Hugging Face):** [Link to your HF Space]

---

## 📁 Depo Yapısı
```text
├── app.py                          # Gradio / Hugging Face Spaces uygulaması
├── requirements.txt                # HF Spaces bağımlılıkları
├── spaceship_titanic_improved.ipynb # Geliştirilmiş Kaggle notebook'u
├── model_artifacts/
│   ├── lgbm_model.pkl              # Eğitilmiş LightGBM modeli (en iyi fold)
│   ├── label_encoders.pkl          # Kategorik sütunlar için LabelEncoder'lar
│   └── feature_info.json           # Özellik listesi ve CV skoru
└── README.md
```

---

## 🚀 Yerel Kurulum

```bash
git clone https://github.com/username/spaceship-titanic
cd spaceship-titanic
pip install -r requirements.txt

# Önce notebook'u Kaggle'da çalıştırıp model_artifacts/ klasörünü indirin
# Ardından uygulamayı başlatın:
python app.py
```

---

## 📬 İletişim
Sorularınız veya katkılarınız için bir Issue açabilir ya da Pull Request gönderebilirsiniz.
