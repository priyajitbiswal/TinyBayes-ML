# Cotton: Fine-Tuned vs. Default (Frozen) MobileNetV3-Small Report

## 1. Experiment Setup
- **Dataset**: Active Cotton split (`2852` train / `714` validation, 7 classes: `Bacterial_Blight, Curl_Virus, Fussarium_Wilt, Healthy, Leaf_Hopper_Jassids, Leaf_Redding, Leaf_Variegation`, `(class, Image_ID)` overlap = `0`).
- **Zero-Leakage Checkpoint Selection**: Stratified 90/10 internal split of `train_split.csv` (`2566` `ft_train` / `286` `ft_dev`). `validation_split.csv` was **not** used for training or model selection.
- **Backbone & Training**: `mobilenet_v3_small(weights=DEFAULT)`, replaced `classifier[3]` with `Linear(1024, 7)`, `CrossEntropyLoss`, `Adam(lr=0.0001)`, `batch_size=32`, `epochs=5`, full-image `224x224` bilinear resize + ImageNet normalization.
- **Best Epoch**: Epoch **4** (`ft_dev` accuracy = **96.50%**).
- **Training Time**: **667.4 s** on `cpu`.
- **Fine-Tuned Checkpoint Size**: **5.95 MB** (`.pth` state_dict).

## 2. Training History

| Epoch | Train Loss | Train Acc | Dev Loss (select) | Dev Acc (select) | Val Loss (audit) | Val Acc (audit) | Time (s) | Best |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 1.2521 | 60.02% | 0.7088 | 76.22% | 0.7290 | 75.21% | 130.9 | Yes |
| 2 | 0.4231 | 87.61% | 0.2663 | 90.21% | 0.2890 | 92.02% | 126.3 | Yes |
| 3 | 0.1926 | 95.05% | 0.1564 | 94.76% | 0.1594 | 95.24% | 141.2 | Yes |
| 4 | 0.1156 | 97.31% | 0.1251 | 96.50% | 0.1248 | 96.36% | 136.0 | Yes |
| 5 | 0.0735 | 98.17% | 0.1175 | 96.15% | 0.1054 | 96.78% | 132.7 |  |

## 3. Default (Frozen) vs. Fine-Tuned MobileNetV3-Small (5 Classifiers on 576-dim Features)

| Model | Default Acc | Fine-Tuned Acc | Acc Gain | Default F1 | Fine-Tuned F1 | F1 Gain | Default RMSE | Fine-Tuned RMSE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Support Vector Machine | 95.38% | **97.76%** | +2.38% | 94.94% | 97.33% | +2.39% | 0.1724 | 0.1565 |
| Jacobi-DMR | 94.82% | **97.48%** | +2.66% | 94.30% | 96.92% | +2.61% | 0.1093 | 0.0796 |
| Ridge Classifier | 94.68% | **97.48%** | +2.80% | 94.06% | 96.92% | +2.86% | 0.2332 | 0.2139 |
| Logistic Regression | 95.10% | **97.48%** | +2.38% | 94.28% | 96.87% | +2.59% | 0.0982 | 0.0801 |
| Random Forest | 91.88% | **96.92%** | +5.04% | 88.77% | 96.59% | +7.82% | 0.1858 | 0.1094 |

## 4. End-to-End Fine-Tuned MobileNetV3-Small Softmax Head

- **Accuracy**: **96.36%**
- **Macro Precision**: 96.73% | **Macro Recall**: 94.98% | **Macro F1**: **95.76%**
- **RMSE**: **0.0913**
- **Val Inference Time** (all 714 images): 11.96 s

*Total script runtime: 792.1 s*
