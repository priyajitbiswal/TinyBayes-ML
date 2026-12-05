# Spatial RGB + Uniform LBP + HOG (859-dim) + Jacobi-DMR Experiment Report

## 3. Results, Computational Requirements, Limitations & Conclusions

### 3.1. Cross-Crop Accuracy & Calibration Comparison

| Crop | Classes | 48-bin RGB (Jacobi) | Spatial-240 RGB (Jacobi) | **Fused-859 (RGB+LBP+HOG)** | Gain vs. 48-bin | Gain vs. Spatial-240 | MobileNetV3 + Jacobi | Gap vs. MobileNetV3 | Spatial-240 RMSE | **Fused-859 RMSE** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Potato** | 3 | 70.35% | 73.84% | **83.14%** | +12.79% | +9.30% | 85.47% | -2.33% | 0.3622 | **0.3145** |
| **Tomato** | 8 | 45.78% | 50.09% | **56.66%** | +10.88% | +6.57% | 76.17% | -19.51% | 0.2848 | **0.2692** |
| **Cotton** | 7 | 55.18% | 57.00% | **73.95%** | +18.77% | +16.95% | 94.82% | -20.87% | 0.2899 | **0.2329** |
| **Rice** | 6 | 59.79% | 64.62% | **72.45%** | +12.66% | +7.83% | 86.81% | -14.36% | 0.2884 | **0.2571** |
| **Cocoa** | 3 | 62.17% | 63.26% | **73.03%** | +10.86% | +9.77% | 82.71% | -9.68% | 0.4124 | **0.3692** |
| **Macro Avg** | — | **58.65%** | **61.76%** | **71.85%** | **+13.19%** | **+10.08%** | **85.20%** | **-13.35%** | **0.3275** | **0.2886** |

### 3.2. Precision, Recall, Macro-F1 & Computational Requirements

| Crop | Macro Precision | Macro Recall | Macro F1 | Train Time (incl. Scaler) | Val Pred Time (incl. Transform) | Val Feature Extract (s) | End-to-End Val Latency (ms/img) | MobileNetV3 Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Potato** | 82.86% | 84.42% | **83.55%** | 0.4938 s | 0.0028 s | 2.37 s | 13.81 ms | 1.31 s |
| **Tomato** | 56.16% | 57.73% | **56.70%** | 0.4752 s | 0.0058 s | 6.34 s | 11.91 ms | 4.43 s |
| **Cotton** | 78.81% | 67.65% | **70.54%** | 0.4994 s | 0.0079 s | 8.82 s | 12.37 ms | 3.45 s |
| **Rice** | 72.43% | 72.34% | **72.32%** | 0.5573 s | 0.0082 s | 11.19 s | 14.62 ms | 2.89 s |
| **Cocoa** | 72.59% | 72.77% | **72.63%** | 0.5084 s | 0.0116 s | 34.76 s | 31.47 ms | 0.70 s |

### 3.3. Key Findings
1. **Substantial Accuracy & Calibration Gains Across Every Crop**:
   - Adding mask-aware Spatial Uniform LBP (295 dims) and HOG (324 dims) with train-only `MinMaxScaler` raised Jacobi-DMR accuracy by **+10.08%** on average over Spatial-240 RGB and **+13.19%** over the 48-bin RGB baseline.
   - RMSE improved on **every single crop** (macro-average RMSE dropped from `0.3275` to **`0.2886`**).
   - **Potato** reached **83.14%** (within **2.33%** of MobileNetV3 + Jacobi-DMR at 85.47%), while **Cotton** jumped **+16.95%** (from 57.00% to **73.95%**) and **Cocoa** jumped **+9.77%** (from 63.26% to **73.03%**).
2. **Impact of Texture + Shape Features**:
   - Cotton's minority/morphological classes (`Fussarium_Wilt` F1 = 0.86, `Leaf_Hopper_Jassids` F1 = 0.57 vs 0.26 previously, `Leaf_Variegation` F1 = 0.56 vs 0.29 previously) and Rice's spot/blight classes (`Healthy` F1 = 0.93, `Sheath_Blight` F1 = 0.76) benefited directly from local texture (LBP) and vein/edge structure (HOG).
3. **Computational Profile**:
   - Solving the $859 \times 859$ closed-form normal equations plus fitting `MinMaxScaler` took **0.48–0.56 s** per crop on CPU, and validation scaling + inference took **2.8–11.6 ms** per entire split (~0.010–0.016 ms/image).
   - Model artifact size remains compact: 859 floats per class plus 2 × 859 scaler vectors (`869 KB` across all 5 crops / 27 classes combined in JSON, requiring zero neural network runtime).

### 3.4. Limitations & Conclusions
1. **Remaining Gap on Fine-Grained Multi-Class Field Foliage**:
   - On 8-class Tomato (**56.66%** vs 76.17%) and 7-class Cotton (**73.95%** vs 94.82%), handcrafted features under a single linear Jacobi-DMR hyperplane still trail MobileNetV3-Small embeddings by **13.35%** on average across crops—particularly when diseases differ by subtle high-level semantics or appear amid heavy outdoor background clutter.
2. **JPEG Decoding Overhead**:
   - End-to-end validation latency (`11.9–31.5 ms/img`) is dominated by image file decoding (especially high-resolution Cocoa images at `31.47 ms/img`), whereas LBP+HOG extraction + linear inference takes only a few milliseconds.
3. **Conclusion**:
   - Fusing Spatial RGB (`240`), mask-protected Uniform LBP (`295`), and HOG (`324`) with leak-free `MinMaxScaler` normalization transforms raw-image Jacobi-DMR from a 58.65% color baseline into a **71.85%** multi-crop classifier without any YOLO or MobileNetV3 dependency—nearly matching MobileNetV3 on Potato (83.14% vs 85.47%) while remaining purely analytical, deterministic, and lightweight.
