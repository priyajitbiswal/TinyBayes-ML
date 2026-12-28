# Rice: Fine-Tuned vs. Default (Frozen) MobileNetV3-Small Report

## 1. Experiment Setup
- **Dataset**: Active Rice split (`3063` train / `766` validation, 6 classes: `Bacterial_Leaf_Blight, Brown_Spot, Healthy, Leaf_Blast, Leaf_Scald, Sheath_Blight`, `(class, Image_ID)` overlap = `0`).
- **Zero-Leakage Checkpoint Selection**: Stratified 90/10 internal split of `train_split.csv` (`2756` `ft_train` / `307` `ft_dev`). `validation_split.csv` was **not** used for training or model selection.
- **Backbone & Training**: `mobilenet_v3_small(weights=DEFAULT)`, replaced `classifier[3]` with `Linear(1024, 6)`, `CrossEntropyLoss`, `Adam(lr=0.0001)`, `batch_size=32`, `epochs=5`, full-image `224x224` bilinear resize + ImageNet normalization.
- **Best Epoch**: Epoch **5** (`ft_dev` accuracy = **92.18%**).
- **Training Time**: **662.9 s** on `cpu`.
- **Fine-Tuned Checkpoint Size**: **5.94 MB** (`.pth` state_dict).

## 2. Training History

| Epoch | Train Loss | Train Acc | Dev Loss (select) | Dev Acc (select) | Val Loss (audit) | Val Acc (audit) | Time (s) | Best |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 1.3370 | 52.10% | 1.1270 | 59.93% | 1.1146 | 58.62% | 143.3 | Yes |
| 2 | 0.7128 | 76.20% | 0.7096 | 75.24% | 0.6525 | 78.72% | 120.8 | Yes |
| 3 | 0.4275 | 86.68% | 0.4658 | 84.69% | 0.4089 | 87.47% | 129.9 | Yes |
| 4 | 0.2586 | 92.13% | 0.3482 | 87.62% | 0.2793 | 91.25% | 135.9 | Yes |
| 5 | 0.1545 | 95.97% | 0.2661 | 92.18% | 0.2125 | 93.34% | 132.7 | Yes |

## 3. Default (Frozen) vs. Fine-Tuned MobileNetV3-Small (5 Classifiers on 576-dim Features)

| Model | Default Acc | Fine-Tuned Acc | Acc Gain | Default F1 | Fine-Tuned F1 | F1 Gain | Default RMSE | Fine-Tuned RMSE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Support Vector Machine | 87.73% | **94.91%** | +7.18% | 87.68% | 94.91% | +7.22% | 0.2184 | 0.1855 |
| Random Forest | 84.33% | **93.86%** | +9.53% | 84.25% | 93.87% | +9.61% | 0.2513 | 0.1650 |
| Logistic Regression | 88.90% | **93.86%** | +4.96% | 88.87% | 93.83% | +4.96% | 0.1688 | 0.1253 |
| Jacobi-DMR | 86.81% | **93.34%** | +6.53% | 86.78% | 93.32% | +6.54% | 0.1812 | 0.1247 |
| Ridge Classifier | 86.95% | **93.34%** | +6.40% | 86.90% | 93.32% | +6.42% | 0.2735 | 0.2420 |

## 4. End-to-End Fine-Tuned MobileNetV3-Small Softmax Head

- **Accuracy**: **93.34%**
- **Macro Precision**: 93.42% | **Macro Recall**: 93.32% | **Macro F1**: **93.34%**
- **RMSE**: **0.1293**
- **Val Inference Time** (all 766 images): 8.40 s

*Total script runtime: 809.7 s*
