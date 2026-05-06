# 🏡 House Prices Prediction — TensorFlow Decision Forests Random Forest

An end-to-end Machine Learning project for predicting house prices using TensorFlow Decision Forests (TF-DF) and Random Forests.

This project demonstrates:
- Data preprocessing
- Feature engineering
- Exploratory Data Analysis (EDA)
- Random Forest regression with TF-DF
- Model evaluation
- Submission file generation for Kaggle competitions

---

# 🚀 Project Overview

The goal of this project is to predict house sale prices based on various property features such as:
- Lot size
- Overall quality
- Year built
- Living area
- Garage size
- Neighborhood
- Basement features
- And many more...

The notebook is designed for Kaggle-style tabular ML competitions and focuses on building a robust baseline using TensorFlow Decision Forests.

---

# 🛠️ Technologies Used

| Category | Tools |
|---|---|
| Language | Python 3 |
| ML Framework | TensorFlow |
| Tree Models | TensorFlow Decision Forests |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Environment | Kaggle / Jupyter Notebook |

---

# 📂 Dataset

This project uses the classic House Prices: Advanced Regression Techniques dataset from Kaggle.

Dataset includes:
- train.csv
- test.csv
- sample_submission.csv

Target variable:
SalePrice

---

# 📊 Workflow

## 1. Data Loading

```python
train_df = pd.read_csv("/kaggle/input/train.csv")
test_df = pd.read_csv("/kaggle/input/test.csv")
```

## 2. Exploratory Data Analysis (EDA)

The notebook performs:
- Missing value analysis
- Feature distribution analysis
- Correlation analysis
- Outlier inspection

## 3. Data Preprocessing

Typical preprocessing steps include:
- Handling missing values
- Encoding categorical variables
- Feature selection
- Removing unnecessary columns

TensorFlow Decision Forests can directly handle many categorical features without extensive preprocessing.

## 4. Model Training

```python
tfdf.keras.RandomForestModel()
```

Advantages:
- Strong baseline performance
- Handles tabular data effectively
- Minimal preprocessing required
- Robust against overfitting

## 5. Prediction & Submission

```python
predictions = model.predict(test_df)
```

Submission output:
submission.csv

---

# 📈 Model Strengths

✅ Handles numerical + categorical data  
✅ Easy to train  
✅ Strong tabular performance  
✅ Interpretable tree-based structure  
✅ Fast experimentation

---

# ⚠️ Common Issues Fixed

| Issue | Solution |
|---|---|
| Missing values causing training errors | Added preprocessing |
| Wrong categorical encoding | Used TF-DF native handling |
| Overfitting | Adjusted tree parameters |
| Submission format mismatch | Corrected CSV export |

---

# 📁 Project Structure

```bash
├── K1_house-prices-prediction-tfdf-rf.ipynb
├── train.csv
├── test.csv
├── sample_submission.csv
├── submission.csv
└── README.md
```

---

# ▶️ Run Locally

## Install dependencies

```bash
pip install tensorflow
pip install tensorflow_decision_forests
pip install pandas numpy matplotlib seaborn
```

## Launch Notebook

```bash
jupyter notebook
```

Open:
K1_house-prices-prediction-tfdf-rf.ipynb

---

# 🧠 TensorFlow Decision Forests

TensorFlow Decision Forests provides production-ready implementations of:
- Random Forests
- Gradient Boosted Trees
- CART
- Distributed tree training

Official documentation:
https://www.tensorflow.org/decision_forests

---

# 📌 Future Improvements

Possible upgrades:
- Hyperparameter optimization
- Feature engineering
- Ensemble models
- XGBoost / LightGBM comparison
- Cross-validation
- Advanced stacking methods

---

# 🏆 Kaggle Competition

House Prices — Advanced Regression Techniques

https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques

---

# 👨‍💻 Author

Created for machine learning experimentation, Kaggle competitions, and portfolio projects.

---

# 📄 License

This project is open-source and available for educational purposes.
