# Potato: Fine-Tuned vs. Default (Frozen) MobileNetV3-Small Report

## 1. Experiment Setup
- **Dataset**: Active Potato split (`686` train / `172` validation, 3 classes: `Early_Blight, Healthy, Late_Blight`, `(class, Image_ID)` overlap = `0`).
- **Zero-Leakage Checkpoint Selection**: Stratified 90/10 internal split of `train_split.csv` (`617` `ft_train` / `69` `ft_dev`). `validation_split.csv` was **not** used for training or model selection.
- **Backbone & Training**: `mobilenet_v3_small(weights=DEFAULT)`, replaced `classifier[3]` with `Linear(1024, 3)`, `CrossEntropyLoss`, `Adam(lr=0.0001)`, `batch_size=32`, `epochs=10`, full-image `224x224` bilinear resize + ImageNet normalization.
- **Best Epoch**: Epoch **8** (`ft_dev` accuracy = **89.86%**).
- **Training Time**: **403.5 s** on `cpu`.
- **Fine-Tuned Checkpoint Size**: **5.93 MB** (`.pth` state_dict).

## 2. Training History

| Epoch | Train Loss | Train Acc | Dev Loss (select) | Dev Acc (select) | Val Loss (audit) | Val Acc (audit) | Time (s) | Best |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 0.8984 | 58.35% | 0.8250 | 59.42% | 0.8858 | 51.16% | 34.5 | Yes |
| 2 | 0.4537 | 87.52% | 0.7252 | 60.87% | 0.8269 | 55.23% | 44.5 | Yes |
| 3 | 0.2618 | 91.41% | 0.5486 | 73.91% | 0.6658 | 68.02% | 44.4 | Yes |
| 4 | 0.1992 | 91.73% | 0.4290 | 79.71% | 0.5467 | 73.84% | 45.9 | Yes |
| 5 | 0.1422 | 95.95% | 0.3134 | 85.51% | 0.4122 | 79.65% | 45.8 | Yes |
| 6 | 0.1043 | 96.76% | 0.2890 | 85.51% | 0.3938 | 81.40% | 51.5 | Yes |
| 7 | 0.0715 | 98.54% | 0.2355 | 89.86% | 0.3514 | 86.63% | 38.5 | Yes |
| 8 | 0.0579 | 98.87% | 0.2209 | 89.86% | 0.3377 | 88.37% | 27.0 | Yes |
| 9 | 0.0365 | 99.68% | 0.2313 | 89.86% | 0.3842 | 87.21% | 26.5 |  |
| 10 | 0.0304 | 99.35% | 0.2146 | 86.96% | 0.3818 | 88.37% | 44.1 |  |

## 3. Default (Frozen) vs. Fine-Tuned MobileNetV3-Small (5 Classifiers on 576-dim Features)

| Model | Default Acc | Fine-Tuned Acc | Acc Gain | Default F1 | Fine-Tuned F1 | F1 Gain | Default RMSE | Fine-Tuned RMSE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 90.12% | **88.95%** | -1.16% | 91.67% | 91.08% | -0.59% | 0.2391 | 0.2587 |
| Support Vector Machine | 90.12% | **87.79%** | -2.33% | 91.68% | 90.14% | -1.54% | 0.2687 | 0.2775 |
| Jacobi-DMR | 85.47% | **86.05%** | +0.58% | 87.55% | 88.38% | +0.82% | 0.2905 | 0.2792 |
| Ridge Classifier | 84.88% | **86.05%** | +1.16% | 87.07% | 88.38% | +1.31% | 0.3132 | 0.2876 |
| Random Forest | 88.37% | **86.05%** | -2.33% | 89.97% | 88.72% | -1.25% | 0.2745 | 0.2290 |

## 4. End-to-End Fine-Tuned MobileNetV3-Small Softmax Head

- **Accuracy**: **88.37%**
- **Macro Precision**: 90.89% | **Macro Recall**: 90.66% | **Macro F1**: **90.59%**
- **RMSE**: **0.2560**
- **Val Inference Time** (all 172 images): 2.92 s

*Total script runtime: 427.5 s*
