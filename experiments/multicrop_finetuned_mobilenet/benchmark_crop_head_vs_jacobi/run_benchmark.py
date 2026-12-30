"""
Fair Size & Runtime Benchmark: Built-in Crop Head vs. Jacobi-DMR Crop Identifier
(plus Disease Classification Jacobi-DMR Head & End-to-End Pipelines)

Measures:
1. Exact FP32 ONNX model sizes:
   - Shared MobileNetV3-Small backbone ONLY (input [1,3,224,224] -> features [1,576])
   - Shared backbone + built-in crop head (input [1,3,224,224] -> crop_logits [1,5])
   - Incremental size of built-in crop head (exact delta + standalone crop_head_only.onnx)
   - Combined dual-output ONNX used in TinyBayes-2 (features [1,576] + crop_logits [1,5])
   - Jacobi-DMR Crop Identifier (formatted JSON, minified JSON, raw FP32 bytes)
   - Jacobi-DMR Disease Classifier (all 5 crops / 27 classes: formatted, minified, raw FP32)
2. Controlled CPU inference latency (same hardware, same 200 official val images,
   fixed seed=42, explicit warm-up, preprocessing measured SEPARATELY):
   - Head-only crop identification: Built-in Crop Head vs. Jacobi-DMR (NO backbone, NO disease head)
   - End-to-end crop identification: Backbone + Built-in Crop Head vs. Backbone + Jacobi-DMR
   - Disease classification head-only (Jacobi-DMR, per crop & macro avg)
   - End-to-end full pipeline (Crop-ID + Disease, excluding & including preprocessing)

Non-destructive: writes ONLY under experiments/multicrop_finetuned_mobilenet/benchmark_crop_head_vs_jacobi/.
"""

import json
import os
import platform
import random
import time

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torchvision.models import mobilenet_v3_small


# ------------------------------------------------------------
# Configuration & Fixed Seeds
# ------------------------------------------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

ML_ROOT = r"c:\Users\priya\Downloads\ok\TinyBayes-ML"
MC_DIR = os.path.join(ML_ROOT, "experiments", "multicrop_finetuned_mobilenet")
CI_DIR = os.path.join(ML_ROOT, "pipelines", "crop_identifier")
OUT_DIR = os.path.join(MC_DIR, "benchmark_crop_head_vs_jacobi")
os.makedirs(OUT_DIR, exist_ok=True)

CROPS_TITLE = ["Cocoa", "Cotton", "Potato", "Rice", "Tomato"]
CROPS_LOWER = ["cocoa", "cotton", "potato", "rice", "tomato"]
IMAGE_SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

WARMUP_RUNS = 20
HEAD_REPEATS = 50        # 200 images * 50 repeats = 10,000 timed inferences per head
E2E_REPEATS = 3          # 200 images * 3 repeats = 600 timed inferences per E2E backbone pipeline


def stats_ms(samples_s: list) -> dict:
    arr = np.asarray(samples_s, dtype=np.float64) * 1000.0
    return {
        "n": int(len(arr)),
        "mean_ms": float(np.mean(arr)),
        "median_ms": float(np.median(arr)),
        "std_ms": float(np.std(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
    }


def export_single_file_onnx(module: nn.Module, dummy: torch.Tensor, path: str, input_names, output_names, dynamic_axes):
    module.eval()
    torch.onnx.export(
        module,
        dummy,
        path,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=17,
        dynamo=False,
    )
    m = onnx.load(path)
    onnx.checker.check_model(m)
    onnx.save(m, path, save_as_external_data=False)
    return os.path.getsize(path)


class MultiTaskModel(nn.Module):
    def __init__(self, num_diseases=27, num_crops=5):
        super().__init__()
        base = mobilenet_v3_small(weights=None)
        self.features = base.features
        self.avgpool = base.avgpool
        self.flatten = nn.Flatten()
        self.neck = nn.Sequential(base.classifier[0], base.classifier[1], base.classifier[2])
        self.disease_head = nn.Linear(1024, num_diseases)
        self.crop_head = nn.Linear(1024, num_crops)


class BackboneOnly(nn.Module):
    def __init__(self, src: MultiTaskModel):
        super().__init__()
        self.features = src.features
        self.avgpool = src.avgpool
        self.flatten = src.flatten

    def forward(self, x):
        return self.flatten(self.avgpool(self.features(x)))


class CropHeadOnly(nn.Module):
    def __init__(self, src: MultiTaskModel):
        super().__init__()
        self.neck = src.neck
        self.crop_head = src.crop_head

    def forward(self, feat):
        return self.crop_head(self.neck(feat))


class BackbonePlusCropHead(nn.Module):
    def __init__(self, src: MultiTaskModel):
        super().__init__()
        self.backbone = BackboneOnly(src)
        self.head = CropHeadOnly(src)

    def forward(self, x):
        return self.head(self.backbone(x))


class BackboneAndCropHeadDual(nn.Module):
    def __init__(self, src: MultiTaskModel):
        super().__init__()
        self.backbone = BackboneOnly(src)
        self.head = CropHeadOnly(src)

    def forward(self, x):
        h = self.backbone(x)
        return h, self.head(h)


def make_ort_session(onnx_path: str) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])


def preprocess_image(path: str) -> np.ndarray:
    with Image.open(path) as img:
        img = img.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
        arr = (np.asarray(img, dtype=np.float32) / 255.0 - MEAN) / STD
        return np.expand_dims(arr.transpose(2, 0, 1), axis=0).astype(np.float32)


def main():
    print("=" * 80)
    print("FAIR BENCHMARK: BUILT-IN CROP HEAD vs. JACOBI-DMR (SIZE & RUNTIME)")
    print("=" * 80)

    # Hardware / environment metadata
    env = {
        "os": platform.platform(),
        "processor": platform.processor(),
        "cpu_count_logical": os.cpu_count(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "onnx": onnx.__version__,
        "onnxruntime": ort.__version__,
        "numpy": np.__version__,
        "ort_providers": ["CPUExecutionProvider"],
        "seed": SEED,
        "warmup_runs": WARMUP_RUNS,
        "head_repeats": HEAD_REPEATS,
        "e2e_repeats": E2E_REPEATS,
    }
    print(f"OS / CPU   : {env['os']} | {env['processor']} ({env['cpu_count_logical']} logical CPUs)")
    print(f"Versions   : Python {env['python']} | PyTorch {env['torch']} | ONNX {env['onnx']} | ORT {env['onnxruntime']}")
    print(f"Protocol   : seed={SEED}, warmup={WARMUP_RUNS}, head_repeats={HEAD_REPEATS}, e2e_repeats={E2E_REPEATS}")

    # ------------------------------------------------------------
    # 1. Load checkpoint & export exact comparable FP32 ONNX models
    # ------------------------------------------------------------
    full_model = MultiTaskModel(num_diseases=27, num_crops=5)
    sd = torch.load(
        os.path.join(MC_DIR, "mobilenet_v3_small_multicrop_finetuned.pth"),
        map_location="cpu",
        weights_only=True,
    )
    full_model.load_state_dict(sd)
    full_model.eval()

    dummy_img = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)
    dummy_feat = torch.randn(1, 576)

    p_backbone = os.path.join(OUT_DIR, "backbone_only.onnx")
    p_bb_head = os.path.join(OUT_DIR, "backbone_plus_crop_head.onnx")
    p_head_only = os.path.join(OUT_DIR, "crop_head_only.onnx")
    p_dual = os.path.join(OUT_DIR, "backbone_and_crop_head_dual.onnx")

    sz_backbone = export_single_file_onnx(
        BackboneOnly(full_model), dummy_img, p_backbone,
        ["input"], ["features"], {"input": {0: "batch_size"}, "features": {0: "batch_size"}},
    )
    sz_bb_head = export_single_file_onnx(
        BackbonePlusCropHead(full_model), dummy_img, p_bb_head,
        ["input"], ["crop_logits"], {"input": {0: "batch_size"}, "crop_logits": {0: "batch_size"}},
    )
    sz_head_only = export_single_file_onnx(
        CropHeadOnly(full_model), dummy_feat, p_head_only,
        ["features"], ["crop_logits"], {"features": {0: "batch_size"}, "crop_logits": {0: "batch_size"}},
    )
    sz_dual = export_single_file_onnx(
        BackboneAndCropHeadDual(full_model), dummy_img, p_dual,
        ["input"], ["features", "crop_logits"],
        {"input": {0: "batch_size"}, "features": {0: "batch_size"}, "crop_logits": {0: "batch_size"}},
    )

    # Load Jacobi-DMR Crop-ID & Disease weights
    ci_json_path = os.path.join(MC_DIR, "crop_identifier_coefficients_multicrop.json")
    dis_json_path = os.path.join(MC_DIR, "jacobi_coefficients_multicrop.json")

    with open(ci_json_path, "r", encoding="utf-8") as f:
        ci_betas_dict = json.load(f)
    with open(dis_json_path, "r", encoding="utf-8") as f:
        dis_betas_dict = json.load(f)

    ci_beta_mat = np.column_stack([np.asarray(ci_betas_dict[c], dtype=np.float32) for c in CROPS_TITLE])  # (576, 5)
    dis_beta_mats = {}
    for crop in CROPS_LOWER:
        cls_names = sorted(dis_betas_dict[crop].keys())
        dis_beta_mats[crop] = (cls_names, np.column_stack([np.asarray(dis_betas_dict[crop][c], dtype=np.float32) for c in cls_names]))

    sz_ci_json = os.path.getsize(ci_json_path)
    sz_ci_min = len(json.dumps(ci_betas_dict, separators=(",", ":")).encode("utf-8"))
    sz_ci_fp32 = ci_beta_mat.nbytes  # 576 * 5 * 4 = 11,520 B

    sz_dis_json = os.path.getsize(dis_json_path)
    sz_dis_min = len(json.dumps(dis_betas_dict, separators=(",", ":")).encode("utf-8"))
    sz_dis_fp32 = sum(mat.nbytes for _, mat in dis_beta_mats.values())  # 576 * 27 * 4 = 62,208 B

    sz_head_delta = sz_bb_head - sz_backbone
    sz_dual_delta = sz_dual - sz_backbone

    size_rows = [
        {"Component": "Shared MobileNetV3-Small Backbone ONLY (FP32 ONNX)", "Bytes": sz_backbone, "KB (1024)": round(sz_backbone / 1024, 2), "MiB (1024^2)": round(sz_backbone / (1024 ** 2), 3), "Params": int(sum(p.numel() for p in BackboneOnly(full_model).parameters()))},
        {"Component": "Backbone + Built-in Crop Head (crop_logits only, FP32 ONNX)", "Bytes": sz_bb_head, "KB (1024)": round(sz_bb_head / 1024, 2), "MiB (1024^2)": round(sz_bb_head / (1024 ** 2), 3), "Params": int(sum(p.numel() for p in BackbonePlusCropHead(full_model).parameters()))},
        {"Component": "Dual-Output ONNX: Backbone + Crop Head (features + crop_logits)", "Bytes": sz_dual, "KB (1024)": round(sz_dual / 1024, 2), "MiB (1024^2)": round(sz_dual / (1024 ** 2), 3), "Params": int(sum(p.numel() for p in BackboneAndCropHeadDual(full_model).parameters()))},
        {"Component": "Incremental Built-in Crop Head (ONNX delta vs. backbone alone)", "Bytes": sz_head_delta, "KB (1024)": round(sz_head_delta / 1024, 2), "MiB (1024^2)": round(sz_head_delta / (1024 ** 2), 3), "Params": int(sum(p.numel() for p in CropHeadOnly(full_model).parameters()))},
        {"Component": "Standalone Built-in Crop Head ONLY (crop_head_only.onnx)", "Bytes": sz_head_only, "KB (1024)": round(sz_head_only / 1024, 2), "MiB (1024^2)": round(sz_head_only / (1024 ** 2), 3), "Params": int(sum(p.numel() for p in CropHeadOnly(full_model).parameters()))},
        {"Component": "Jacobi-DMR Crop Identifier (formatted JSON, 5x576)", "Bytes": sz_ci_json, "KB (1024)": round(sz_ci_json / 1024, 2), "MiB (1024^2)": round(sz_ci_json / (1024 ** 2), 3), "Params": int(ci_beta_mat.size)},
        {"Component": "Jacobi-DMR Crop Identifier (minified JSON, 5x576)", "Bytes": sz_ci_min, "KB (1024)": round(sz_ci_min / 1024, 2), "MiB (1024^2)": round(sz_ci_min / (1024 ** 2), 3), "Params": int(ci_beta_mat.size)},
        {"Component": "Jacobi-DMR Crop Identifier (raw FP32 binary, 5x576)", "Bytes": sz_ci_fp32, "KB (1024)": round(sz_ci_fp32 / 1024, 2), "MiB (1024^2)": round(sz_ci_fp32 / (1024 ** 2), 3), "Params": int(ci_beta_mat.size)},
        {"Component": "Jacobi-DMR Disease Classifier (all 5 crops / 27 cls, formatted JSON)", "Bytes": sz_dis_json, "KB (1024)": round(sz_dis_json / 1024, 2), "MiB (1024^2)": round(sz_dis_json / (1024 ** 2), 3), "Params": int(sum(m.size for _, m in dis_beta_mats.values()))},
        {"Component": "Jacobi-DMR Disease Classifier (all 5 crops / 27 cls, raw FP32)", "Bytes": sz_dis_fp32, "KB (1024)": round(sz_dis_fp32 / 1024, 2), "MiB (1024^2)": round(sz_dis_fp32 / (1024 ** 2), 3), "Params": int(sum(m.size for _, m in dis_beta_mats.values()))},
        {"Component": "Pipeline A Total (Backbone + Jacobi Crop-ID + Jacobi Disease, JSON)", "Bytes": sz_backbone + sz_ci_json + sz_dis_json, "KB (1024)": round((sz_backbone + sz_ci_json + sz_dis_json) / 1024, 2), "MiB (1024^2)": round((sz_backbone + sz_ci_json + sz_dis_json) / (1024 ** 2), 3), "Params": int(sum(p.numel() for p in BackboneOnly(full_model).parameters()) + ci_beta_mat.size + sum(m.size for _, m in dis_beta_mats.values()))},
        {"Component": "Pipeline B Total (Dual ONNX w/ Built-in Crop Head + Jacobi Disease)", "Bytes": sz_dual + sz_dis_json, "KB (1024)": round((sz_dual + sz_dis_json) / 1024, 2), "MiB (1024^2)": round((sz_dual + sz_dis_json) / (1024 ** 2), 3), "Params": int(sum(p.numel() for p in BackboneAndCropHeadDual(full_model).parameters()) + sum(m.size for _, m in dis_beta_mats.values()))},
    ]
    size_df = pd.DataFrame(size_rows)
    size_df.to_csv(os.path.join(OUT_DIR, "size_comparison.csv"), index=False)

    print("\n=== 1. MODEL SIZE COMPARISON (EXACT FP32 ONNX & JSON) ===")
    print(size_df.to_string(index=False))
    print(f"\nBuilt-in Crop Head vs. Jacobi-DMR Crop-ID size ratio:")
    print(f"  vs. formatted JSON : {sz_head_delta / sz_ci_json:.1f}x larger (+{(sz_head_delta - sz_ci_json)/1024:.1f} KB / +{(sz_head_delta - sz_ci_json)/(1024**2):.3f} MiB)")
    print(f"  vs. raw FP32 bytes : {sz_head_delta / sz_ci_fp32:.1f}x larger (+{(sz_head_delta - sz_ci_fp32)/1024:.1f} KB / +{(sz_head_delta - sz_ci_fp32)/(1024**2):.3f} MiB)")
    print(f"  Dual-output ONNX delta vs. backbone alone: +{sz_dual_delta:,} B (+{sz_dual_delta/(1024**2):.3f} MiB)")

    # ------------------------------------------------------------
    # 2. Load the 200 official Crop-ID validation images (exact order)
    # ------------------------------------------------------------
    val_df = pd.read_csv(os.path.join(CI_DIR, "val_dataset_manifest.csv")).reset_index(drop=True)
    paths = val_df["path"].tolist()
    true_crops = val_df["crop"].tolist()
    assert len(paths) == 200

    # Measure preprocessing separately (after 10 warm-up reads)
    for p in paths[:10]:
        _ = preprocess_image(p)
    prep_times = []
    input_tensors = []
    for p in paths:
        t0 = time.perf_counter()
        arr = preprocess_image(p)
        prep_times.append(time.perf_counter() - t0)
        input_tensors.append(arr)
    prep_stats = stats_ms(prep_times)

    # Create ORT sessions
    sess_bb = make_ort_session(p_backbone)
    sess_bb_head = make_ort_session(p_bb_head)
    sess_head_only = make_ort_session(p_head_only)
    sess_dual = make_ort_session(p_dual)

    # Pre-extract 576-dim features for all 200 images (used for head-only benchmarks!)
    feat_list = [sess_bb.run(["features"], {"input": x})[0].astype(np.float32) for x in input_tensors]
    feat_vecs = [f[0] for f in feat_list]  # shape (576,)

    # Sanity verify predictions match between standalone head & dual ONNX
    head_preds_chk = [int(np.argmax(sess_head_only.run(["crop_logits"], {"features": f})[0][0])) for f in feat_list]
    dual_preds_chk = [int(np.argmax(sess_dual.run(["features", "crop_logits"], {"input": x})[1][0])) for x in input_tensors]
    assert head_preds_chk == dual_preds_chk, "Mismatch between standalone head and dual ONNX!"
    crop_head_acc_200 = sum(CROPS_TITLE[p] == t for p, t in zip(head_preds_chk, true_crops)) / len(true_crops) * 100.0
    jacobi_preds_chk = [int(np.argmax(f @ ci_beta_mat)) for f in feat_vecs]
    jacobi_acc_200 = sum(CROPS_TITLE[p] == t for p, t in zip(jacobi_preds_chk, true_crops)) / len(true_crops) * 100.0
    print(f"\nParity check passed: standalone crop head == dual ONNX (200/200). Acc: Built-in={crop_head_acc_200:.2f}%, Jacobi={jacobi_acc_200:.2f}%")

    # ------------------------------------------------------------
    # 3. Warm-up & Timed Benchmarks (Head-Only, E2E Crop-ID, Disease Head, Full Pipeline)
    # ------------------------------------------------------------
    # 3A. HEAD-ONLY: Built-in Crop Head (ONNX Runtime, [1,576] -> [1,5])
    for i in range(WARMUP_RUNS):
        _ = sess_head_only.run(["crop_logits"], {"features": feat_list[i % 200]})
    t_head_onnx = []
    for _ in range(HEAD_REPEATS):
        for f in feat_list:
            t0 = time.perf_counter()
            out = sess_head_only.run(["crop_logits"], {"features": f})[0][0]
            _ = int(np.argmax(out))
            t_head_onnx.append(time.perf_counter() - t0)
    s_head_onnx = stats_ms(t_head_onnx)

    # 3B. HEAD-ONLY: Jacobi-DMR Crop Identifier (NumPy dot product, (576,) @ (576,5))
    for i in range(WARMUP_RUNS):
        _ = int(np.argmax(feat_vecs[i % 200] @ ci_beta_mat))
    t_head_jacobi = []
    for _ in range(HEAD_REPEATS):
        for f in feat_vecs:
            t0 = time.perf_counter()
            scores = np.dot(f, ci_beta_mat)
            _ = int(np.argmax(scores))
            t_head_jacobi.append(time.perf_counter() - t0)
    s_head_jacobi = stats_ms(t_head_jacobi)

    # 3C. HEAD-ONLY: Jacobi-DMR Disease Classifier (per crop & overall avg on same 200 images)
    per_crop_dis_rows = []
    all_dis_times = []
    for c_lower, c_title in zip(CROPS_LOWER, CROPS_TITLE):
        cls_names, dmat = dis_beta_mats[c_lower]
        c_feats = [feat_vecs[i] for i in range(200) if true_crops[i] == c_title]
        for i in range(WARMUP_RUNS):
            _ = int(np.argmax(np.dot(c_feats[i % len(c_feats)], dmat)))
        ct = []
        for _ in range(HEAD_REPEATS):
            for f in c_feats:
                t0 = time.perf_counter()
                sc = np.dot(f, dmat)
                e = np.exp(sc - np.max(sc))
                _ = e / np.sum(e)
                dt = time.perf_counter() - t0
                ct.append(dt)
                all_dis_times.append(dt)
        st = stats_ms(ct)
        per_crop_dis_rows.append({
            "Crop": c_title,
            "Classes": len(cls_names),
            "Timed Calls": st["n"],
            "Mean (ms)": round(st["mean_ms"], 5),
            "Median (ms)": round(st["median_ms"], 5),
            "P95 (ms)": round(st["p95_ms"], 5),
        })
    per_crop_dis_df = pd.DataFrame(per_crop_dis_rows)
    per_crop_dis_df.to_csv(os.path.join(OUT_DIR, "per_crop_disease_head_runtime.csv"), index=False)
    s_dis_head = stats_ms(all_dis_times)

    # 3D. BACKBONE ONLY ([1,3,224,224] -> [1,576])
    for i in range(WARMUP_RUNS):
        _ = sess_bb.run(["features"], {"input": input_tensors[i % 200]})
    t_bb = []
    for _ in range(E2E_REPEATS):
        for x in input_tensors:
            t0 = time.perf_counter()
            _ = sess_bb.run(["features"], {"input": x})[0]
            t_bb.append(time.perf_counter() - t0)
    s_bb = stats_ms(t_bb)

    # 3E. E2E CROP-ID: Backbone + Built-in Crop Head (NO preprocessing, NO disease head)
    for i in range(WARMUP_RUNS):
        _ = sess_bb_head.run(["crop_logits"], {"input": input_tensors[i % 200]})
    t_e2e_crop_head = []
    for _ in range(E2E_REPEATS):
        for x in input_tensors:
            t0 = time.perf_counter()
            logits = sess_bb_head.run(["crop_logits"], {"input": x})[0][0]
            _ = int(np.argmax(logits))
            t_e2e_crop_head.append(time.perf_counter() - t0)
    s_e2e_crop_head = stats_ms(t_e2e_crop_head)

    # 3F. E2E CROP-ID: Backbone + Jacobi-DMR (NO preprocessing, NO disease head)
    t_e2e_crop_jacobi = []
    for _ in range(E2E_REPEATS):
        for x in input_tensors:
            t0 = time.perf_counter()
            feat = sess_bb.run(["features"], {"input": x})[0][0]
            scores = np.dot(feat, ci_beta_mat)
            _ = int(np.argmax(scores))
            t_e2e_crop_jacobi.append(time.perf_counter() - t0)
    s_e2e_crop_jacobi = stats_ms(t_e2e_crop_jacobi)

    # 3G. E2E FULL PIPELINE A: Backbone + Jacobi Crop-ID + Jacobi Disease (NO preprocessing)
    t_full_a = []
    for _ in range(E2E_REPEATS):
        for idx, x in enumerate(input_tensors):
            c_lower = true_crops[idx].lower()
            _, dmat = dis_beta_mats[c_lower]
            t0 = time.perf_counter()
            feat = sess_bb.run(["features"], {"input": x})[0][0]
            _ = int(np.argmax(np.dot(feat, ci_beta_mat)))
            sc = np.dot(feat, dmat)
            e = np.exp(sc - np.max(sc))
            _ = e / np.sum(e)
            t_full_a.append(time.perf_counter() - t0)
    s_full_a = stats_ms(t_full_a)

    # 3H. E2E FULL PIPELINE B: Dual ONNX (Backbone + Built-in Crop Head) + Jacobi Disease (NO preprocessing)
    for i in range(WARMUP_RUNS):
        _ = sess_dual.run(["features", "crop_logits"], {"input": input_tensors[i % 200]})
    t_full_b = []
    for _ in range(E2E_REPEATS):
        for idx, x in enumerate(input_tensors):
            c_lower = true_crops[idx].lower()
            _, dmat = dis_beta_mats[c_lower]
            t0 = time.perf_counter()
            feats, logits = sess_dual.run(["features", "crop_logits"], {"input": x})
            _ = int(np.argmax(logits[0]))
            sc = np.dot(feats[0], dmat)
            e = np.exp(sc - np.max(sc))
            _ = e / np.sum(e)
            t_full_b.append(time.perf_counter() - t0)
    s_full_b = stats_ms(t_full_b)

    def make_row(label, preproc_incl, st):
        return {
            "Benchmark": label,
            "Preprocessing Included": preproc_incl,
            "Timed Calls": st["n"],
            "Mean (ms/img)": round(st["mean_ms"], 4),
            "Median (ms/img)": round(st["median_ms"], 4),
            "Std (ms)": round(st["std_ms"], 4),
            "P95 (ms/img)": round(st["p95_ms"], 4),
        }

    rt_rows = [
        make_row("Image Preprocessing (decode + 224x224 bilinear + norm)", "Only preproc", prep_stats),
        make_row("HEAD-ONLY: Jacobi-DMR Crop Identifier (NumPy)", "No", s_head_jacobi),
        make_row("HEAD-ONLY: Built-in Crop Head (ONNX Runtime)", "No", s_head_onnx),
        make_row("HEAD-ONLY: Jacobi-DMR Disease Head (avg, 5 crops)", "No", s_dis_head),
        make_row("Backbone ONLY (MobileNetV3-Small ONNX, 576-dim)", "No", s_bb),
        make_row("E2E Crop-ID: Backbone + Jacobi-DMR", "No", s_e2e_crop_jacobi),
        make_row("E2E Crop-ID: Backbone + Built-in Crop Head", "No", s_e2e_crop_head),
        make_row("E2E Crop-ID: Backbone + Jacobi-DMR", "Yes (+mean preproc)", {"n": s_e2e_crop_jacobi["n"], "mean_ms": s_e2e_crop_jacobi["mean_ms"] + prep_stats["mean_ms"], "median_ms": s_e2e_crop_jacobi["median_ms"] + prep_stats["median_ms"], "std_ms": s_e2e_crop_jacobi["std_ms"], "p95_ms": s_e2e_crop_jacobi["p95_ms"] + prep_stats["p95_ms"]}),
        make_row("E2E Crop-ID: Backbone + Built-in Crop Head", "Yes (+mean preproc)", {"n": s_e2e_crop_head["n"], "mean_ms": s_e2e_crop_head["mean_ms"] + prep_stats["mean_ms"], "median_ms": s_e2e_crop_head["median_ms"] + prep_stats["median_ms"], "std_ms": s_e2e_crop_head["std_ms"], "p95_ms": s_e2e_crop_head["p95_ms"] + prep_stats["p95_ms"]}),
        make_row("FULL Pipeline A: Backbone + Jacobi Crop-ID + Jacobi Disease", "No", s_full_a),
        make_row("FULL Pipeline B: Dual ONNX (Crop Head) + Jacobi Disease", "No", s_full_b),
        make_row("FULL Pipeline A: Backbone + Jacobi Crop-ID + Jacobi Disease", "Yes (+mean preproc)", {"n": s_full_a["n"], "mean_ms": s_full_a["mean_ms"] + prep_stats["mean_ms"], "median_ms": s_full_a["median_ms"] + prep_stats["median_ms"], "std_ms": s_full_a["std_ms"], "p95_ms": s_full_a["p95_ms"] + prep_stats["p95_ms"]}),
        make_row("FULL Pipeline B: Dual ONNX (Crop Head) + Jacobi Disease", "Yes (+mean preproc)", {"n": s_full_b["n"], "mean_ms": s_full_b["mean_ms"] + prep_stats["mean_ms"], "median_ms": s_full_b["median_ms"] + prep_stats["median_ms"], "std_ms": s_full_b["std_ms"], "p95_ms": s_full_b["p95_ms"] + prep_stats["p95_ms"]}),
    ]
    rt_df = pd.DataFrame(rt_rows)
    rt_df.to_csv(os.path.join(OUT_DIR, "runtime_comparison.csv"), index=False)

    print("\n=== 2. RUNTIME COMPARISON (MS / IMAGE, AFTER WARM-UP) ===")
    print(rt_df.to_string(index=False))

    print("\n=== 3. PER-CROP DISEASE HEAD-ONLY RUNTIME (JACOBI-DMR) ===")
    print(per_crop_dis_df.to_string(index=False))

    head_speedup = s_head_onnx["mean_ms"] / s_head_jacobi["mean_ms"]
    e2e_overhead = s_e2e_crop_head["mean_ms"] - s_e2e_crop_jacobi["mean_ms"]
    print(f"\nKey ratios:")
    print(f"  Head-only latency: Built-in Crop Head is {head_speedup:.1f}x slower than Jacobi-DMR ({s_head_onnx['mean_ms']:.4f} ms vs {s_head_jacobi['mean_ms']:.4f} ms)")
    print(f"  E2E Crop-ID overhead (model-only): +{e2e_overhead:.4f} ms/img ({s_e2e_crop_head['mean_ms']:.3f} ms vs {s_e2e_crop_jacobi['mean_ms']:.3f} ms)")

    full_json = {
        "environment": env,
        "accuracy_check_200_images": {
            "built_in_crop_head_acc_pct": crop_head_acc_200,
            "jacobi_dmr_crop_id_acc_pct": jacobi_acc_200,
        },
        "size_comparison": size_rows,
        "runtime_comparison": rt_rows,
        "per_crop_disease_head_runtime": per_crop_dis_rows,
        "ratios": {
            "head_only_onnx_vs_jacobi_speed_ratio": float(head_speedup),
            "head_delta_vs_jacobi_json_size_ratio": float(sz_head_delta / sz_ci_json),
            "head_delta_vs_jacobi_fp32_size_ratio": float(sz_head_delta / sz_ci_fp32),
            "e2e_crop_id_overhead_ms": float(e2e_overhead),
        },
    }
    with open(os.path.join(OUT_DIR, "benchmark_results.json"), "w", encoding="utf-8") as f:
        json.dump(full_json, f, indent=2)
    print(f"\nSaved all benchmark artifacts to: {OUT_DIR}")


if __name__ == "__main__":
    main()
