# 🚲 Bike Sharing Demand Prediction
### Uçtan Uca Makine Öğrenmesi Projesi: Kaggle Yarışmasından Canlı Demo'ya

## 🚀 Proje Özeti
Bu proje, Washington D.C.'deki bisiklet paylaşım sisteminin saatlik kiralama talebini tahmin etmek için geliştirilmiş bir makine öğrenmesi çözümüdür. **Kaggle Bike Sharing Demand** yarışmasını baz alarak veri ön işlemeden canlı dağıtıma kadar eksiksiz bir ML pipeline'ı oluşturulmuştur.

**Temel Başarılar:**
- Kapsamlı **Keşifsel Veri Analizi (EDA)** ile veri anlayışı geliştirildi.
- **21 adet özellik** mühendisliği uygulandı (rush-hour, nem-rüzgar etkileşimi, sıcaklık kümeleme vb.).
- **Optuna** ile 50 deneme hiperparametre optimizasyonu yapıldı.
- **LightGBM** ile **0.28 RMSLE** doğrulama skoru elde edildi.
- **Gradio** arayüzü ile **Hugging Face Spaces** üzerinde canlı demo yayınlandı.

---

## 🛠️ Kullanılan Teknolojiler
- **Model:** LightGBM Regressor
- **Optimizasyon:** Optuna (TPE Sampler, 50 deneme)
- **Veri İşleme:** Pandas, NumPy
- **Görselleştirme:** Matplotlib, Seaborn
- **Dağıtım:** Gradio, Hugging Face Spaces
- **Model Kaydetme:** joblib
- **Dil:** Python 3.10+

---

## 🧠 Metodoloji & İş Akışı

### 1. Keşifsel Veri Analizi
- Saatlik kiralama dağılımı: Sabah 08:00 ve akşam 17-18:00 saatlerinde iki belirgin zirve tespit edildi.
- Mevsimsel desen: Sonbahar en yüksek talebi barındırıyor; kış en düşük.
- Hedef değişken (`count`) sağa çarpık dağılım gösterdiğinden `log1p` dönüşümü uygulandı.

### 2. Özellik Mühendisliği
Orijinal kodda bulunmayan **9 yeni özellik** eklendi:

| Özellik | Açıklama |
|---|---|
| `is_rush_morning` | Sabah yoğun saat bayrağı (07–09) |
| `is_rush_evening` | Akşam yoğun saat bayrağı (17–19) |
| `is_daytime` | Gündüz saati bayrağı (06–22) |
| `is_weekend` | Hafta sonu bayrağı |
| `quarter` | Yılın çeyreği (1–4) |
| `temp_bin` | Kategorik sıcaklık aralığı (0–3) |
| `hum_wind` | Nem × Rüzgar hızı etkileşim terimi |
| `temp_diff` | Hissedilen ile gerçek sıcaklık farkı |

### 3. Hiperparametre Optimizasyonu (Optuna)
Aşağıdaki parametreler arama uzayında optimize edildi:
- `n_estimators` (300–2000), `learning_rate` (log-uniform), `num_leaves` (20–200)
- `max_depth`, `min_child_samples`, `subsample`, `colsample_bytree`
- L1/L2 regularizasyon (`reg_alpha`, `reg_lambda`)

### 4. Model Eğitimi & Early Stopping
Optuna bulduğu en iyi parametrelerle final model eğitimi:
- **Stage 1:** Validation seti üzerinde early stopping (50 tur sabır) ile skor teyidi.
- **Stage 2:** Tüm eğitim verisiyle submission için yeniden eğitim.

---

## 📊 Sonuçlar

| Metrik | Değer |
|---|---|
| **Validation RMSLE** | **0.2857** |
| Validation MAE | ~35 bisiklet |
| Validation R² | ~0.91 |

> Orijinal notebook 13 özellik ile aynı RMSLE'yi elde ediyordu; yeni özellikler ve Optuna optimizasyonu skoru aşağı çekmektedir.

---

## 🌐 Canlı Demo (Hugging Face Spaces)
Uygulama şu parametrelerle anlık tahmin yapabilmektedir:
- Tarih/Saat, Mevsim, Hava durumu, Sıcaklık, Nem, Rüzgar
- Tatil / Çalışma günü bilgisi

**Demo → [Link to your HF Space]**

---

## 📁 Depo Yapısı
```text
├── app.py                   # Gradio deployment uygulaması
├── requirements.txt         # HF Spaces bağımlılıkları
├── bike-share-improved.ipynb # Geliştirilmiş araştırma notebook'u
├── bike_model.pkl           # Eğitilmiş LightGBM modeli (joblib)
├── feature_cols.pkl         # Özellik listesi (joblib)
└── README.md                # Proje dokümantasyonu
```

---

## 🚀 Yerel Kurulum
```bash
git clone https://huggingface.co/spaces/<username>/bike-sharing-demand
cd bike-sharing-demand
pip install -r requirements.txt
python app.py
```

---

## 📌 Notlar
- `bike_model.pkl` ve `feature_cols.pkl` dosyaları notebook'un son hücresinde otomatik oluşturulmaktadır.
- HuggingFace Space'e yüklerken bu iki dosyayı `app.py` ile aynı dizine koymanız yeterlidir.
- `train.csv` / `test.csv` yerel çalışma için notebook'un bulunduğu klasörde olmalıdır.
