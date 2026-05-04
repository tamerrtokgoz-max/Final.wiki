# 🚢 Titanic Survival Prediction with TensorFlow Decision Forests
### An End-to-End ML Pipeline: From Kaggle Competition to Live Deployment

## 🚀 Proje Genel Bakış

Bu proje, tarihin en ünlü felaketlerinden biri olan Titanic'te yolcuların hayatta kalıp kalmayacağını tahmin etmek için **TensorFlow Decision Forests** tabanlı bir makine öğrenmesi pipeline'ı sunmaktadır. Temel hedef; kapsamlı özellik mühendisliği, hiperparametre optimizasyonu ve ensemble teknikleriyle yüksek doğruluk elde ederek modeli canlı bir demo olarak dağıtmaktır.

**Temel Başarılar:**
- Orijinal notebook'a kıyasla **gelişmiş özellik mühendisliği** (Title, FamilySize, Deck, Fare_band, Age_band).
- `RandomSearch` ile **200+ deneme** içeren otomatik hiperparametre optimizasyonu.
- 100 farklı seed ile **Ensemble modelleme** (honest GBT).
- **HuggingFace Spaces** üzerinde canlı etkileşimli demo dağıtımı.

---

## 🛠️ Teknoloji Yığını

- **Framework:** TensorFlow / TensorFlow Decision Forests
- **Model:** GradientBoostedTreesModel (Ensemble)
- **Optimizasyon:** TF-DF RandomSearch Tuner
- **Deployment:** Streamlit, HuggingFace Spaces
- **Dil:** Python 3.10

---

## 🧠 Metodoloji ve İş Akışı

### 1. Gelişmiş Özellik Mühendisliği

Orijinal notebook'taki temel dönüşümlerin ötesinde aşağıdaki özellikler eklendi:

| Özellik | Açıklama |
|---|---|
| `Title` | İsimden unvan çıkarımı; nadir unvanlar `Rare` kategorisinde gruplanır |
| `FamilySize` | `SibSp + Parch + 1` ile hesaplanan toplam aile büyüklüğü |
| `IsAlone` | Yolcunun yalnız seyahat edip etmediğini gösteren ikili bayrak |
| `Deck` | Kabin numarasından güverte harfi (eksik → `U`) |
| `Fare_band` | Ücretin çeyreklik dilimlere göre kategorize edilmiş versiyonu |
| `Age_band` | Yaşın Child/Teen/Young/Adult/Senior kategorilerine ayrılması |
| `Age` doldurma | Ortalama yerine **unvana göre medyan** kullanımı |

### 2. Model Mimarisi

Sırayla üç model eğitilir; en iyi model kaydedilir:

```
[Model 1] Baseline GBT        — Varsayılan parametreler
[Model 2] Improved GBT        — El ile ayarlanmış en iyi parametreler
[Model 3] Tuned GBT           — RandomSearch ile 200 deneme
[Final]   Ensemble (×100 GBT) — Farklı seed + honest=True
```

### 3. Ensemble Stratejisi

- 100 GBT modeli, farklı `random_seed` değerleriyle eğitilir.
- `honest=True` parametresi; ağaç yapısı ve yaprak değerleri için ayrı örnekler kullanarak varyansı azaltır.
- Olasılıklar ortalaması alınarak nihai tahmin üretilir.

---

## 📊 Sonuçlar

| Model | Self-Eval Accuracy |
|---|---|
| Baseline GBT | ~0.862 |
| Improved GBT | ~0.881 |
| Tuned GBT | ~0.889 |
| **Ensemble (×100)** | **~0.893** |

> Self-evaluation değerleri hold-out validation seti üzerinden hesaplanmaktadır.

---

## 🗂️ Depo Yapısı

```text
├── app.py                         # Streamlit HuggingFace uygulaması
├── requirements.txt               # HF Spaces bağımlılıkları
├── model_meta.json                # Özellik meta verisi (inference için)
├── titanic_gbt_model/             # Kaydedilmiş TF SavedModel
│   ├── saved_model.pb
│   └── variables/
├── notebooks/
│   └── titanic_tfdf_improved.ipynb  # Geliştirilmiş Kaggle notebook'u
└── README.md
```

---

## 🚀 HuggingFace Spaces'e Deploy

### Adım 1 — Notebook'u çalıştır ve modeli kaydet
```bash
# Kaggle'da notebook'u çalıştır; çıktı olarak üretilir:
#   titanic_gbt_model/
#   model_meta.json
#   submission_ensemble.csv
```

### Adım 2 — HuggingFace Space oluştur
1. [huggingface.co/new-space](https://huggingface.co/new-space) adresine git.
2. SDK olarak **Streamlit** seç.
3. Bu repodaki dosyaları Space'e yükle:
   - `app.py`
   - `requirements.txt`
   - `model_meta.json`
   - `titanic_gbt_model/` klasörü

### Adım 3 — Canlı Demo
Space build tamamlandıktan sonra demo otomatik olarak başlar. Sol panel üzerinden yolcu özelliklerini girerek anlık tahmin alabilirsiniz.

---

## 🔗 Proje Bağlantıları

- **Kaggle Notebook:** [Linki buraya ekle]
- **Canlı Demo (HuggingFace):** [Linki buraya ekle]

---

## 📌 Notlar

- Model HuggingFace'in ücretsiz CPU ortamında çalışır; GPU gerekmez.
- TF-DF 1.8.1 ve TensorFlow-CPU 2.15.0 ile test edilmiştir.
- `tensorflow-cpu` kullanımı, Spaces'in bellek sınırını aşmamak için tercih edilmiştir.
