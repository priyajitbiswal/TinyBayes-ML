# Shared Multi-Crop Balanced Fine-Tuned MobileNetV3-Small Report

## 1. Setup & Zero-Leakage Guarantee
- **Balanced Training**: Exact **`1200` samples/crop/epoch** (`20.0%` each across Cocoa, Cotton, Potato, Rice, Tomato → `6,000` imgs/epoch) with mild `1/sqrt(class_count)` intra-crop weighting and gentle training augmentations (horizontal flip, ±15° rotation, light color jitter).
- **Multi-Task Objective**: Shared 576-dim MobileNetV3-Small backbone → `Linear(576, 1024)` neck → **27-class Disease Head + 5-class Crop Head** (`L = L_disease + 0.5 * L_crop`).
- **Zero Leakage**: Excluded all **`174`** overlapping `crop_identifier/val_dataset_manifest.csv` images AND all **`3,290`** disease `validation_split.csv` images from the backbone pool (`12,974` clean imgs → `11,676` `ft_train` / `1,298` `ft_dev`).
- **Training**: `6` epochs (`AdamW`, `lr=0.0002`, `CosineAnnealingLR`, `batch_size=32`) completed in **`2280.2 s`** on `cpu`. Best epoch: **`6/6`** (`DevMacroDis = 85.93%`).
- **Single Shared Backbone**: Only **1 ONNX backbone (`3.772 MiB` / `3.956 MB` exported)** serves all 5 disease heads **and** the Crop Identifier gatekeeper!

## 2. Training History

| Epoch | Train Loss | Tr Dis Acc | Tr Crop Acc | Dev Loss | Dev Macro Dis | Dev Crop Acc | Time (s) | Best |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 1.6988 | 54.90% | 85.02% | 0.9411 | 70.82% | 94.53% | 497.4 | Yes |
| 2 | 0.6955 | 78.63% | 95.42% | 0.6728 | 79.02% | 96.07% | 422.3 | Yes |
| 3 | 0.5675 | 82.65% | 95.95% | 0.5808 | 81.35% | 97.00% | 357.9 | Yes |
| 4 | 0.4389 | 86.35% | 96.95% | 0.5225 | 84.15% | 97.15% | 347.0 | Yes |
| 5 | 0.3762 | 88.32% | 97.82% | 0.4781 | 85.20% | 97.69% | 340.0 | Yes |
| 6 | 0.3581 | 89.13% | 97.48% | 0.4606 | 85.93% | 97.69% | 314.7 | Yes |

## 3. Disease Classification — Jacobi-DMR (3-Way Comparison)

| Crop | Classes | Val | Default (1 frozen) | Per-Crop FT (5 backbones) | **Shared MC-FT (1 backbone)** | Gain vs Def | vs Per-Crop FT | MC-FT F1 | MC-FT RMSE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cocoa** | 3 | 1105 | 82.71% | 88.96% | **87.87%** | **+5.16%** | -1.09% | 87.73% | 0.2531 |
| **Cotton** | 7 | 714 | 94.82% | 97.48% | **97.48%** | **+2.66%** | +0.00% | 96.47% | 0.0749 |
| **Potato** | 3 | 172 | 85.47% | 86.05% | **91.86%** | **+6.40%** | +5.81% | 93.43% | 0.2269 |
| **Rice** | 6 | 766 | 86.81% | 93.34% | **93.60%** | **+6.79%** | +0.26% | 93.60% | 0.1295 |
| **Tomato** | 8 | 533 | 76.17% | 81.99% | **80.68%** | **+4.50%** | -1.31% | 81.26% | 0.1842 |
| **Macro Avg** | **27** | **3,290** | **85.20%** | **89.56%** | **90.30%** | **+5.10%** | **+0.74%** | **90.50%** | **0.1737** |

## 4. Crop Identifier Comparison (0% Leaked)

| Model | Official Val Acc (200) | Official Val F1 (200) | Official RMSE (200) | Full Disease Val Acc (3,290) | Full Disease Val F1 (3,290) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Default Frozen MobileNetV3 + Jacobi-DMR (lambda=5) | **88.50%** | 88.18% | 0.1959 | **83.43%** | 74.90% |
| Shared Multi-Crop FT + Jacobi-DMR (lambda=5) | **88.50%** | 88.43% | 0.1805 | **92.28%** | 88.25% |
| Shared Multi-Crop FT + End-to-End Crop Head | **90.00%** | 89.86% | 0.1689 | **97.87%** | 95.86% |

*Total script runtime: 2989.3 s*
