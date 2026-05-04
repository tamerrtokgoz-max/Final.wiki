# 🧠 Synthetic Image Attribution (Deep Learning)

## 🚀 Overview
End-to-end pipeline for classifying synthetic image sources using ConvNeXt (timm) with PyTorch.

## 🔧 Improvements Applied
- Fixed dataset path handling
- Added robust Dataset class (no missing img_dir)
- Fixed negative stride numpy issue (array.copy())
- Added mixed precision training (AMP)
- Added early stopping & scheduler
- Stratified K-Fold support
- Proper validation loop & metrics
- Saved best model (.pth)

## 🤖 Model
- ConvNeXt Tiny (timm)
- Transfer Learning + Fine-tuning

## 📊 Performance
- Improved validation stability
- Reduced overfitting via augmentation

## 🧪 Usage
Train:
```
python train.py
```

Inference:
```
python infer.py
```

## 🌐 Hugging Face
- Streamlit app ready
- Upload model to HF Spaces

## 📁 Structure
```
app.py
train.py
infer.py
requirements.txt
model.pth
```
