# Cocoa: Fine-Tuned vs. Default (Frozen) MobileNetV3-Small Report

## 1. Experiment Setup
- **Dataset**: Active Cocoa split (`4418` train / `1105` validation, 3 classes: `anthracnose, cssvd, healthy`, zero overlap).
- **Zero-Leakage Checkpoint Selection**: Stratified 90/10 internal split of `train_split.csv` (`3976` `ft_train` / `442` `ft_dev`). `validation_split.csv` was **not** used for training or model selection.
- **Backbone & Training** (matching `TinyBayes-Assets/notebook2_v2.ipynb`): `mobilenet_v3_small(weights=DEFAULT)`, replaced `classifier[3]` with `Linear(1024, 3)`, `CrossEntropyLoss`, `Adam(lr=0.0001)`, `batch_size=32`, `epochs=5`, full-image `224x224` bilinear resize + ImageNet normalization.
- **Best Epoch**: Epoch **4** (`ft_dev` accuracy = **90.05%**).
- **Training Time**: **1001.4 s** on `cpu`.
- **Fine-Tuned Checkpoint Size**: **5.93 MB** (`.pth` state_dict).

## 2. Training History

| Epoch | Train Loss | Train Acc | Dev Loss (select) | Dev Acc (select) | Val Loss (audit) | Val Acc (audit) | Time (s) | Best |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 0.7309 | 69.64% | 0.4492 | 85.07% | 0.4496 | 83.53% | 240.7 | Yes |
| 2 | 0.3929 | 84.98% | 0.3601 | 87.78% | 0.3461 | 86.06% | 190.5 | Yes |
| 3 | 0.2821 | 89.16% | 0.3278 | 89.59% | 0.3109 | 89.32% | 192.5 | Yes |
| 4 | 0.1929 | 92.96% | 0.3041 | 90.05% | 0.2930 | 89.50% | 195.5 | Yes |
| 5 | 0.1379 | 95.35% | 0.3496 | 88.24% | 0.3105 | 89.05% | 182.0 |  |

## 3. Default (Frozen) vs. Fine-Tuned MobileNetV3-Small (5 Classifiers on 576-dim Features)

| Model | Default Acc | Fine-Tuned Acc | Acc Gain | Default F1 | Fine-Tuned F1 | F1 Gain | Default RMSE | Fine-Tuned RMSE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Support Vector Machine | 84.71% | **90.50%** | +5.79% | 84.53% | 90.41% | +5.87% | 0.3043 | 0.2647 |
| Random Forest | 79.37% | **89.50%** | +10.14% | 78.94% | 89.42% | +10.48% | 0.3574 | 0.2466 |
| Jacobi-DMR | 82.71% | **88.96%** | +6.24% | 82.44% | 88.88% | +6.44% | 0.2966 | 0.2336 |
| Ridge Classifier | 82.53% | **88.96%** | +6.43% | 82.26% | 88.88% | +6.62% | 0.3281 | 0.2801 |
| Logistic Regression | 82.35% | **88.33%** | +5.97% | 82.18% | 88.23% | +6.05% | 0.2904 | 0.2519 |

## 4. End-to-End Fine-Tuned MobileNetV3-Small Softmax Head

- **Accuracy**: **89.50%**
- **Macro Precision**: 89.51% | **Macro Recall**: 89.26% | **Macro F1**: **89.38%**
- **RMSE**: **0.2305**
- **Val Inference Time** (all 1105 images): 10.74 s

*Total script runtime: 1455.8 s*
