# Spatial RGB Histogram (240-dim) + Jacobi-DMR Experiment Report

## 4. Results, Limitations & Conclusions

### 4.1. Summary Comparison Across All 5 Crops

| Crop | Classes | 48-bin RGB (Jacobi) | **240-dim Spatial RGB (Jacobi)** | Gain vs. 48-bin | MobileNetV3 + Jacobi | Gap vs. MobileNetV3 | 48-bin RMSE | Spatial-240 RMSE | Spatial-240 Train (s) | Spatial-240 Val Pred (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Potato** | 3 | 70.35% | **73.84%** | **+3.49%** | 85.47% | -11.63% | 0.3631 | **0.3622** | 0.1276 s | 0.0005 s |
| **Tomato** | 8 | 45.78% | **50.09%** | **+4.32%** | 76.17% | -26.08% | 0.2938 | **0.2848** | 0.1350 s | 0.0011 s |
| **Cotton** | 7 | 55.18% | **57.00%** | **+1.82%** | 94.82% | -37.82% | **0.2877** | 0.2899 | 0.1773 s | 0.0013 s |
| **Rice** | 6 | 59.79% | **64.62%** | **+4.83%** | 86.81% | -22.19% | 0.3057 | **0.2884** | 0.1662 s | 0.0015 s |
| **Cocoa** | 3 | 62.17% | **63.26%** | **+1.09%** | 82.71% | -19.46% | **0.4099** | 0.4124 | 0.1975 s | 0.0020 s |
| **Macro Avg** | — | **58.65%** | **61.76%** | **+3.11%** | **85.20%** | **-23.43%** | **0.3320** | **0.3275** | **0.1607 s** | **0.0013 s** |

*(Note: MobileNetV3 + Jacobi-DMR execution times recorded in `model_comparison.csv` were 1.31 s for Potato, 4.43 s for Tomato, 3.45 s for Cotton, 2.89 s for Rice, and 0.70 s for Cocoa.)*

### 4.2. Key Findings
1. **Consistent Improvement Over Global 48-Bin RGB**:
   - Adding aspect-ratio-preserving padding, explicit border masking, and `2×2` quadrant histograms improved Jacobi-DMR accuracy on **every single crop** (+1.09% on Cocoa up to +4.83% on Rice, with a **+3.11%** macro-average gain).
   - Probability calibration (RMSE) also improved on Potato, Tomato, and Rice (macro-average RMSE dropped from 0.3320 to 0.3275).
2. **Negligible Classifier Overhead**:
   - Solving the $240 \times 240$ closed-form normal equations took only **0.13–0.20 s** per crop on CPU, and validation inference across an entire split took **0.5–2.0 ms** (~0.0018–0.0026 ms/image once features are extracted).
   - Model coefficient storage remains tiny (e.g., $240 \times 8 = 1{,}920$ floats for the largest 8-class Tomato head).
3. **Why Rice and Tomato Gained Most (+4.83% and +4.32%)**:
   - Separating global color distribution from `2×2` regional color distributions gives the linear model coarse foreground-vs-background and center-vs-margin awareness without losing local translation invariance inside each quadrant.

### 4.3. Limitations
1. **Linear Hyperplane Capacity vs. Deep Spatial Hierarchies**:
   - Even with 240 spatial color features, Jacobi-DMR still trails MobileNetV3-Small + Jacobi-DMR by **-11.63% to -37.82%** (macro-average **-23.43%**). Raw color bins cannot capture fine-grained morphological texture (e.g., vein clearing in Cotton `Leaf_Variegation` at 0.29 F1 or `Leaf_Hopper_Jassids` at 0.26 F1, or subtle lesion shapes in Tomato `Early_Blight` at 0.26 F1).
2. **Background Clutter in In-Field Photos**:
   - Without leaf segmentation/cropping (YOLO), quadrant histograms still include natural field soil and adjacent foliage within the unpadded region.
3. **Image Decoding Dominates Runtime on High-Resolution Photos**:
   - While Jacobi-DMR classification takes <2 ms, decoding high-resolution JPEGs (especially Cocoa's 1,105 validation images at 32.24 ms/img) accounts for nearly all end-to-end preprocessing latency.

### 4.4. Conclusion
Aspect-ratio-preserving padding with explicit pixel masking and `1×1 + 2×2` spatial RGB histograms provides a strict, consistent improvement over global 48-bin RGB histograms (**+3.11%** average accuracy gain across 5 crops) while keeping Jacobi-DMR's closed-form training (<0.20 s) and sub-2 ms inference intact. However, a **23.43%** average accuracy gap remains relative to MobileNetV3-Small + Jacobi-DMR, confirming that while coarse spatial color histograms meaningfully strengthen purely classical linear features, lightweight deep convolutional representations remain essential for high-accuracy fine-grained plant pathology in unconstrained field imagery.
