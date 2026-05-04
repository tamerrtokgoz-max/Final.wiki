Flower Classification using Transfer Learning
Objective
This project aims to classify 104 different species of flowers using deep learning. We leverage PyTorch, the timm library (PyTorch Image Models), and TFRecord datasets for efficient data loading.

Key Features
Backbone: Pre-trained state-of-the-art models (e.g., Vision Transformers or ResNet variants).
Optimization: Mixed Precision Training (AMP) for faster GPU utilization.
Pipeline: High-performance data fetching from TFRecords.
Hyperparameters: Automated scaling and learning rate scheduling.

🏁 Model Architecture
The model utilizes a Transfer Learning strategy. We replace the final classification head of a pre-trained backbone to match our 104 flower classes.

Process Flow:

Input: Normalized flower images (
 or 
).
Feature Extractor: Pre-trained weights from ImageNet.
Global Pooling: Reduces spatial dimensions to a feature vector.
Head: Fully connected layers with Dropout for regularization.
Output: Logits for 104 categories.

📊 Performance Evaluation
To understand where the model confuses specific flower types (e.g., distinguishing between different types of Lilies), we use a Confusion Matrix.

Diagonal: Represents correct predictions.
Off-diagonal: Highlights specific species that share similar visual features (color, petal shape).

🏁 Summary
The model successfully converged with a validation accuracy of 97.06%. The use of AMP (Automatic Mixed Precision) significantly reduced training time without sacrificing precision. Future improvements could include Test Time Augmentation (TTA) or ensembling multiple timm architectures.


https://www.kaggle.com/code/tamertokgz/flowerclassification/notebook
https://huggingface.co/spaces/TamerTokgoz/FlowerClassification
<img width="1220" height="495" alt="image" src="https://github.com/user-attachments/assets/f9720e5d-197a-41c3-8761-8bf011170742" />


<img width="469" height="631" alt="image" src="https://github.com/user-attachments/assets/22dd566b-d8f7-4b07-abe6-d8b97fed33f3" />

<img width="1560" height="656" alt="image" src="https://github.com/user-attachments/assets/8db88a66-b005-4ed1-9c9f-21a12eb7cc08" />
