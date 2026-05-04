# 📈 Stock Market Signal — Predict Next Day Returns

> **Kaggle Competition:** Stock Market Signal: Predict Next Day Returns  
> **Görev:** Ertesi gün hisse senedi getirisinin pozitif mi negatif mi olacağını tahmin et  
> **Metrik:** ROC-AUC

---

## 🗂️ İçindekiler

- [Problem Tanımı](#problem-tanımı)
- [Yaklaşım](#yaklaşım)
- [Özellik Mühendisliği](#özellik-mühendisliği)
- [Model](#model)
- [Sonuçlar](#sonuçlar)
- [Kurulum](#kurulum)
- [Kullanım](#kullanım)
- [Dosya Yapısı](#dosya-yapısı)

---

## Problem Tanımı

Her satır bir hisse senedinin belirli bir güne ait teknik göstergelerini içermektedir. Hedef değişken (`target`), ertesi günün getirisinin pozitif (1) mi yoksa negatif/sıfır (0) mı olacağını belirtir.

**Temel özellikler:**

| Grup | Sütunlar |
|---|---|
| Momentum | `momentum_20d`, `return_1d`, `return_5d` |
| Volatilite | `volatility_20d` |
| Teknik Göstergeler | `rsi_14`, `bb_position` |
| Hacim | `volume_sma_ratio_10`, `volume_sma_ratio_20` |

---

## Yaklaşım

```
Ham Veri
   │
   ▼
Özellik Mühendisliği  ←─ Polars (hız)
   │  vol_mom_interaction
   │  rsi_bb_signal
   │  volume_acceleration
   │  short_term_avg_return
   ▼
5-Fold KFold CV
   │
   ▼
XGBoost (binary:logistic)
   │  early stopping
   │  L2 regularization
   ▼
OOF tahminleri → AUC
Test tahminleri → submission.csv
```

---

## Özellik Mühendisliği

**Pandas yerine Polars** kullanılarak büyük veri setlerinde 3–5× hız kazanımı sağlanmıştır.

| Yeni Özellik | Formül | Mantık |
|---|---|---|
| `vol_mom_interaction` | `volatility_20d × momentum_20d` | Yüksek volatilitede güçlü momentum = güçlü sinyal |
| `rsi_bb_signal` | `rsi_14 × bb_position` | Trend hem güçlü hem aşırı alım/satım bölgesindeyse |
| `volume_acceleration` | `vol_sma_10 / (vol_sma_20 + ε)` | Kısa vadeli hacim artışı uzun vadeye göre ivmeleniyor mu? |
| `short_term_avg_return` | `(return_1d + return_5d) / 2` | Kısa vadeli ortalama getiri momenti |

---

## Model

**XGBoost** ile 5-Fold cross-validation:

```python
params = {
    'objective'            : 'binary:logistic',
    'eval_metric'          : 'auc',
    'max_depth'            : 8,
    'learning_rate'        : 0.01,
    'subsample'            : 0.8,
    'colsample_bytree'     : 0.8,
    'min_child_weight'     : 5,
    'reg_lambda'           : 10,      # L2 regularization
    'early_stopping_rounds': 100,
    'tree_method'          : 'hist',  # GPU uyumlu histogram yöntemi
    'n_estimators'         : 1000,
}
```

**Neden bu parametreler?**
- `min_child_weight=5` + `reg_lambda=10` → finansal verinin gürültüsüne karşı overfitting önleme
- `early_stopping_rounds=100` → gereksiz ağaç büyümesini engeller
- `tree_method='hist'` → hem CPU hem GPU'da hızlı çalışır

---

## Sonuçlar

| Fold | AUC |
|------|-----|
| Fold 1 | *~0.5x* |
| Fold 2 | *~0.5x* |
| Fold 3 | *~0.5x* |
| Fold 4 | *~0.5x* |
| Fold 5 | *~0.5x* |
| **OOF Genel** | **~0.5x** |

> Kaggle'da çalıştırıldığında gerçek skorlar burada güncellenecek.

---

## Kurulum

```bash
git clone https://github.com/<kullaniciadi>/stock-market-signal-predict-ndr.git
cd stock-market-signal-predict-ndr

pip install -r requirements.txt
```

**requirements.txt:**
```
numpy
pandas
polars
xgboost
scikit-learn
```

---

## Kullanım

### Kaggle Notebook olarak

1. Notebook'u Kaggle'a yükle
2. Yarışma datasını `/kaggle/input/competitions/...` yoluna bağla
3. *Run All* ile çalıştır → `submission.csv` üretilir

### Lokal ortamda

```bash
# Veri yollarını düzenle (script içinde)
python stock_market_signal_predict_ndr.py
```

---

## Dosya Yapısı

```
├── stock-market-signal-predict-ndr.ipynb   # Kaggle notebook
├── stock_market_signal_predict_ndr.py      # Temiz Python scripti
├── submission.csv                          # Model çıktısı (git-ignored)
├── requirements.txt
└── README.md
```

---

## Notlar & Geliştirme Fikirleri

- [ ] `shuffle=True` ile KFold dene (zaman serisi sızıntısına dikkat)
- [ ] LightGBM / CatBoost ensembleleri ekle
- [ ] Hisse senedi bazlı lag özellikleri (`stock_id` gruplandırmalı)
- [ ] Optuna ile hiperparametre optimizasyonu
- [ ] SHAP değerleri ile özellik yorumlanabilirliği

---

## Lisans

MIT
