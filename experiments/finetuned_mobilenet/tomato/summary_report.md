# Tomato: Fine-Tuned vs. Default (Frozen) MobileNetV3-Small Report

## 1. Experiment Setup
- **Dataset**: Active Tomato split (`2129` train / `533` validation, 8 classes: `Bacterial_Spot, Early_Blight, Healthy, Late_Blight, Leaf_Mold, Mosaic_Virus, Septoria_Spot, Yellow_Virus`, `(class, Image_ID)` overlap = `0`).
- **Zero-Leakage Checkpoint Selection**: Stratified 90/10 internal split of `train_split.csv` (`1916` `ft_train` / `213` `ft_dev`). `validation_split.csv` was **not** used for training or model selection.
- **Backbone & Training**: `mobilenet_v3_small(weights=DEFAULT)`, replaced `classifier[3]` with `Linear(1024, 8)`, `CrossEntropyLoss`, `Adam(lr=0.0001)`, `batch_size=32`, `epochs=5`, full-image `224x224` bilinear resize + ImageNet normalization.
- **Best Epoch**: Epoch **4** (`ft_dev` accuracy = **84.98%**).
- **Training Time**: **483.5 s** on `cpu`.
- **Fine-Tuned Checkpoint Size**: **5.95 MB** (`.pth` state_dict).

## 2. Training History

| Epoch | Train Loss | Train Acc | Dev Loss (select) | Dev Acc (select) | Val Loss (audit) | Val Acc (audit) | Time (s) | Best |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 1.6894 | 45.30% | 1.3366 | 53.05% | 1.3389 | 55.16% | 99.6 | Yes |
| 2 | 0.9492 | 71.92% | 0.7460 | 76.06% | 0.8359 | 71.86% | 91.5 | Yes |
| 3 | 0.6120 | 81.47% | 0.5083 | 84.04% | 0.6437 | 77.86% | 96.4 | Yes |
| 4 | 0.4597 | 85.65% | 0.4477 | 84.98% | 0.5917 | 81.05% | 93.8 | Yes |
| 5 | 0.3315 | 89.41% | 0.4183 | 84.51% | 0.5344 | 81.80% | 101.9 |  |

## 3. Default (Frozen) vs. Fine-Tuned MobileNetV3-Small (5 Classifiers on 576-dim Features)

| Model | Default Acc | Fine-Tuned Acc | Acc Gain | Default F1 | Fine-Tuned F1 | F1 Gain | Default RMSE | Fine-Tuned RMSE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Support Vector Machine | 80.30% | **82.55%** | +2.25% | 81.02% | 83.02% | +2.00% | 0.2182 | 0.2096 |
| Jacobi-DMR | 76.17% | **81.99%** | +5.82% | 76.86% | 82.60% | +5.75% | 0.2044 | 0.1775 |
| Ridge Classifier | 76.17% | **81.80%** | +5.63% | 76.87% | 82.41% | +5.55% | 0.2667 | 0.2496 |
| Random Forest | 74.86% | **80.86%** | +6.00% | 75.47% | 81.31% | +5.85% | 0.2469 | 0.1982 |
| Logistic Regression | 77.11% | **80.68%** | +3.56% | 77.76% | 81.44% | +3.68% | 0.2017 | 0.1884 |

## 4. End-to-End Fine-Tuned MobileNetV3-Small Softmax Head

- **Accuracy**: **81.05%**
- **Macro Precision**: 82.24% | **Macro Recall**: 81.20% | **Macro F1**: **81.12%**
- **RMSE**: **0.1844**
- **Val Inference Time** (all 533 images): 5.94 s

*Total script runtime: 573.4 s*
