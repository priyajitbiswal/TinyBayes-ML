"""
Fine-tune MobileNetV3-Small on Cocoa (active 5,523-image stratified 80/20 split)
and compare against default (frozen) MobileNetV3-Small across all 5 classifiers
plus the end-to-end softmax head.

Reference: TinyBayes-Assets/notebook2_v2.ipynb
Baseline protocol: TinyBayes-ML/notebooks/cocoa.ipynb

Strict non-destructive policy:
- Does NOT modify or delete any existing files.
- Reads data/dataset/cocoa/ and data/dataset/cocoa/run/* strictly read-only.
- Writes all outputs strictly under experiments/finetuned_mobilenet/cocoa/.
"""

import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC


# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------
ML_ROOT = r"c:\Users\priya\Downloads\ok\TinyBayes-ML"
DATA_ROOT = os.path.join(ML_ROOT, "data", "dataset", "cocoa")
DEFAULT_RUN_DIR = os.path.join(DATA_ROOT, "run")
OUT_DIR = os.path.join(ML_ROOT, "experiments", "finetuned_mobilenet", "cocoa")
os.makedirs(OUT_DIR, exist_ok=True)

RANDOM_STATE = 42
IMAGE_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 5
LEARNING_RATE = 1e-4
INTERNAL_DEV_FRACTION = 0.10  # Carved from train_split.csv only (zero val leakage)

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def set_seeds(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def softmax_2d(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def compute_rmse(probs: np.ndarray, y_true_idx: np.ndarray, num_classes: int) -> float:
    one_hot = np.eye(num_classes, dtype=np.float64)[y_true_idx]
    return float(np.sqrt(np.mean((probs.astype(np.float64) - one_hot) ** 2)))


def load_single_image(args):
    idx, path = args
    with Image.open(path) as img:
        img = img.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
        arr = np.asarray(img, dtype=np.uint8)
    return idx, arr


def preload_images(df: pd.DataFrame, data_root: str, max_workers: int = 8) -> np.ndarray:
    n = len(df)
    images = np.empty((n, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    tasks = [
        (i, os.path.join(data_root, str(row["class"]), str(row["Image_ID"])))
        for i, (_, row) in enumerate(df.iterrows())
    ]
    t0 = time.time()
    done = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for idx, arr in pool.map(load_single_image, tasks, chunksize=32):
            images[idx] = arr
            done += 1
            if done % 1000 == 0 or done == n:
                print(f"  Loaded {done}/{n} images ({time.time() - t0:.1f}s)...", flush=True)
    return images


class InMemoryLeafDataset(Dataset):
    def __init__(self, images: np.ndarray, labels: np.ndarray):
        self.images = images
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        arr = self.images[idx].astype(np.float32) / 255.0
        arr = (arr - MEAN) / STD
        tensor = torch.from_numpy(arr.transpose(2, 0, 1)).contiguous()
        return tensor, int(self.labels[idx])


def eval_torch_model(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device):
    model.eval()
    total_loss = 0.0
    total_n = 0
    all_logits = []
    all_labels = []
    t0 = time.time()
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels_dev = labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels_dev)
            bs = images.size(0)
            total_loss += float(loss.item()) * bs
            total_n += bs
            all_logits.append(logits.cpu().numpy())
            all_labels.append(labels.numpy())
    elapsed = time.time() - t0
    logits_arr = np.concatenate(all_logits, axis=0)
    labels_arr = np.concatenate(all_labels, axis=0)
    preds_arr = np.argmax(logits_arr, axis=1)
    acc = float(accuracy_score(labels_arr, preds_arr))
    return total_loss / total_n, acc, logits_arr, preds_arr, labels_arr, elapsed


def extract_features_torch(feature_extractor: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    feature_extractor.eval()
    feats = []
    t0 = time.time()
    with torch.no_grad():
        for images, _ in loader:
            images = images.to(device)
            f = feature_extractor(images)
            feats.append(f.cpu().numpy())
    out = np.concatenate(feats, axis=0)
    print(f"  Extracted {out.shape} in {time.time() - t0:.2f}s", flush=True)
    return out


def compute_metrics_dict(
    name: str,
    y_true_cls: np.ndarray,
    y_pred_cls: np.ndarray,
    probs: np.ndarray,
    class_names: list,
    train_time: float,
    pred_time: float,
):
    cls_to_idx = {c: i for i, c in enumerate(class_names)}
    y_true_idx = np.array([cls_to_idx[c] for c in y_true_cls])
    acc = float(accuracy_score(y_true_cls, y_pred_cls))
    mp = float(precision_score(y_true_cls, y_pred_cls, labels=class_names, average="macro", zero_division=0))
    mr = float(recall_score(y_true_cls, y_pred_cls, labels=class_names, average="macro", zero_division=0))
    mf1 = float(f1_score(y_true_cls, y_pred_cls, labels=class_names, average="macro", zero_division=0))
    rmse = compute_rmse(probs, y_true_idx, len(class_names))
    report = classification_report(y_true_cls, y_pred_cls, labels=class_names, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true_cls, y_pred_cls, labels=class_names).tolist()
    return {
        "row": {
            "Model": name,
            "Accuracy (%)": acc * 100.0,
            "Macro Precision (%)": mp * 100.0,
            "Macro Recall (%)": mr * 100.0,
            "Macro F1 (%)": mf1 * 100.0,
            "RMSE": rmse,
            "Train Time (s)": train_time,
            "Val Pred Time (s)": pred_time,
        },
        "detail": {
            "accuracy": acc,
            "macro_precision": mp,
            "macro_recall": mr,
            "macro_f1": mf1,
            "rmse": rmse,
            "train_time_s": train_time,
            "val_pred_time_s": pred_time,
            "classification_report": report,
            "confusion_matrix": cm,
        },
    }


def run_all_classifiers(X_train, y_train, X_val, y_val, class_names, save_jacobi_path=None):
    results_rows = []
    details = {}
    cls_to_idx = {c: i for i, c in enumerate(class_names)}

    # 1. Jacobi-DMR (exact formulation from TinyBayes-ML/notebooks/cocoa.ipynb)
    t_train0 = time.time()
    y_train_df = pd.DataFrame({"c": y_train})
    y_one_hot = pd.get_dummies(y_train_df["c"])
    for cls in class_names:
        if cls not in y_one_hot.columns:
            y_one_hot[cls] = 0
    y_one_hot = y_one_hot[class_names]

    N = len(X_train)
    a = 1.0 / N
    b = 1.0 / N
    k = 1.0
    identity = np.eye(X_train.shape[1], dtype=np.float32)
    regularization_lambda = 1.0

    XtX_reg = np.matmul(X_train.T, X_train) + regularization_lambda * identity
    beta_mat = np.zeros((X_train.shape[1], len(class_names)), dtype=np.float32)
    jacobi_coeffs = {}
    for j, cls in enumerate(class_names):
        y_c = y_one_hot[cls].values
        eta = np.log((y_c + a) / (1.0 + k * b))
        Xty = np.matmul(X_train.T, eta)
        beta = np.linalg.solve(XtX_reg, Xty)
        jacobi_coeffs[cls] = beta
        beta_mat[:, j] = beta
    t_train = time.time() - t_train0

    t_pred0 = time.time()
    scores = np.matmul(X_val, beta_mat)
    probs = softmax_2d(scores)
    preds = np.array([class_names[i] for i in np.argmax(scores, axis=1)])
    t_pred = time.time() - t_pred0

    if save_jacobi_path:
        with open(save_jacobi_path, "w", encoding="utf-8") as f:
            json.dump({cls: [float(v) for v in jacobi_coeffs[cls]] for cls in class_names}, f, indent=4)

    res = compute_metrics_dict("Jacobi-DMR", y_val, preds, probs, class_names, t_train, t_pred)
    results_rows.append(res["row"])
    details["Jacobi-DMR"] = res["detail"]

    # 2. Support Vector Machine (RBF)
    t_train0 = time.time()
    svm_model = SVC(kernel="rbf", C=1.0, gamma="scale", random_state=RANDOM_STATE)
    svm_model.fit(X_train, y_train)
    t_train = time.time() - t_train0

    t_pred0 = time.time()
    preds = svm_model.predict(X_val)
    dec = svm_model.decision_function(X_val)
    # Align columns to class_names order
    col_order = [list(svm_model.classes_).index(c) for c in class_names]
    probs = softmax_2d(dec[:, col_order])
    t_pred = time.time() - t_pred0

    res = compute_metrics_dict("Support Vector Machine", y_val, preds, probs, class_names, t_train, t_pred)
    results_rows.append(res["row"])
    details["Support Vector Machine"] = res["detail"]

    # 3. Ridge Classifier
    t_train0 = time.time()
    ridge_model = RidgeClassifier(alpha=1.0, random_state=RANDOM_STATE)
    ridge_model.fit(X_train, y_train)
    t_train = time.time() - t_train0

    t_pred0 = time.time()
    preds = ridge_model.predict(X_val)
    dec = ridge_model.decision_function(X_val)
    col_order = [list(ridge_model.classes_).index(c) for c in class_names]
    probs = softmax_2d(dec[:, col_order])
    t_pred = time.time() - t_pred0

    res = compute_metrics_dict("Ridge Classifier", y_val, preds, probs, class_names, t_train, t_pred)
    results_rows.append(res["row"])
    details["Ridge Classifier"] = res["detail"]

    # 4. Logistic Regression (matches cocoa.ipynb exact call: L2 default, C=1.0, max_iter=1000)
    t_train0 = time.time()
    lr_model = LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_STATE)
    lr_model.fit(X_train, y_train)
    t_train = time.time() - t_train0

    t_pred0 = time.time()
    preds = lr_model.predict(X_val)
    proba = lr_model.predict_proba(X_val)
    col_order = [list(lr_model.classes_).index(c) for c in class_names]
    probs = proba[:, col_order]
    t_pred = time.time() - t_pred0

    res = compute_metrics_dict("Logistic Regression", y_val, preds, probs, class_names, t_train, t_pred)
    results_rows.append(res["row"])
    details["Logistic Regression"] = res["detail"]

    # 5. Random Forest (100 trees)
    t_train0 = time.time()
    rf_model = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)
    rf_model.fit(X_train, y_train)
    t_train = time.time() - t_train0

    t_pred0 = time.time()
    preds = rf_model.predict(X_val)
    proba = rf_model.predict_proba(X_val)
    col_order = [list(rf_model.classes_).index(c) for c in class_names]
    probs = proba[:, col_order]
    t_pred = time.time() - t_pred0

    res = compute_metrics_dict("Random Forest", y_val, preds, probs, class_names, t_train, t_pred)
    results_rows.append(res["row"])
    details["Random Forest"] = res["detail"]

    return pd.DataFrame(results_rows), details


def main():
    t_global = time.time()
    set_seeds(RANDOM_STATE)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 70, flush=True)
    print("COCOA MOBILENETV3-SMALL FINE-TUNING EXPERIMENT", flush=True)
    print("=" * 70, flush=True)
    print(f"Device       : {device} (CPU threads: {torch.get_num_threads()})", flush=True)
    print(f"Output Dir   : {OUT_DIR}", flush=True)
    print(f"Hyperparams  : epochs={EPOCHS}, batch_size={BATCH_SIZE}, lr={LEARNING_RATE}, optimizer=Adam", flush=True)
    print(f"Dev Split    : {int(INTERNAL_DEV_FRACTION*100)}% stratified carved from train_split.csv (zero val leakage)", flush=True)

    # ------------------------------------------------------------
    # 1. Load exact active Cocoa splits (read-only)
    # ------------------------------------------------------------
    with open(os.path.join(DEFAULT_RUN_DIR, "class_names.json"), "r", encoding="utf-8") as f:
        class_names = json.load(f)
    num_classes = len(class_names)
    cls_to_idx = {c: i for i, c in enumerate(class_names)}

    df_train = pd.read_csv(os.path.join(DEFAULT_RUN_DIR, "train_split.csv"))
    df_val = pd.read_csv(os.path.join(DEFAULT_RUN_DIR, "validation_split.csv"))

    overlap = len(set(df_train["Image_ID"]).intersection(set(df_val["Image_ID"])))
    assert overlap == 0, f"Data leakage detected! Overlap={overlap}"
    print(f"\nClasses      : {class_names}", flush=True)
    print(f"Train split  : {len(df_train)} images | Val split: {len(df_val)} images | Overlap: {overlap}", flush=True)

    # Carve internal dev split strictly from train_split.csv for best-epoch selection
    ft_train_idx, ft_dev_idx = train_test_split(
        np.arange(len(df_train)),
        test_size=INTERNAL_DEV_FRACTION,
        stratify=df_train["class"].values,
        random_state=RANDOM_STATE,
    )
    print(f"Fine-tune split (inside train_split only): {len(ft_train_idx)} ft_train / {len(ft_dev_idx)} ft_dev", flush=True)

    # ------------------------------------------------------------
    # 2. Preload resized 224x224 images into RAM once
    # ------------------------------------------------------------
    print("\nPreloading training images (224x224 bilinear RGB)...", flush=True)
    train_images = preload_images(df_train, DATA_ROOT, max_workers=8)
    print("Preloading validation images (224x224 bilinear RGB)...", flush=True)
    val_images = preload_images(df_val, DATA_ROOT, max_workers=8)

    y_train_all_idx = np.array([cls_to_idx[c] for c in df_train["class"].values], dtype=np.int64)
    y_val_all_idx = np.array([cls_to_idx[c] for c in df_val["class"].values], dtype=np.int64)

    ft_train_loader = DataLoader(
        InMemoryLeafDataset(train_images[ft_train_idx], y_train_all_idx[ft_train_idx]),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )
    ft_dev_loader = DataLoader(
        InMemoryLeafDataset(train_images[ft_dev_idx], y_train_all_idx[ft_dev_idx]),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )
    full_train_loader = DataLoader(
        InMemoryLeafDataset(train_images, y_train_all_idx),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )
    val_loader = DataLoader(
        InMemoryLeafDataset(val_images, y_val_all_idx),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    # ------------------------------------------------------------
    # 3. Build & fine-tune MobileNetV3-Small (matching notebook2_v2.ipynb)
    # ------------------------------------------------------------
    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
    num_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(num_features, num_classes)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_model_path = os.path.join(OUT_DIR, "mobilenet_v3_small_cocoa_finetuned.pth")
    best_dev_acc = -1.0
    best_dev_loss = float("inf")
    best_epoch = -1
    history_rows = []

    print("\nStarting fine-tuning...", flush=True)
    t_ft_start = time.time()
    for epoch in range(1, EPOCHS + 1):
        t_ep = time.time()
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in ft_train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            bs = images.size(0)
            running_loss += float(loss.item()) * bs
            correct += int((torch.argmax(outputs, dim=1) == labels).sum().item())
            total += bs

        train_loss = running_loss / total
        train_acc = correct / total

        dev_loss, dev_acc, _, _, _, _ = eval_torch_model(model, ft_dev_loader, criterion, device)
        # Observation-only audit on held-out val split (NOT used for checkpoint selection)
        val_loss, val_acc, _, _, _, _ = eval_torch_model(model, val_loader, criterion, device)
        ep_time = time.time() - t_ep

        is_best = (dev_acc > best_dev_acc) or (dev_acc == best_dev_acc and dev_loss < best_dev_loss)
        if is_best:
            best_dev_acc = dev_acc
            best_dev_loss = dev_loss
            best_epoch = epoch
            torch.save(model.state_dict(), best_model_path)

        history_rows.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "dev_loss": dev_loss,
            "dev_accuracy": dev_acc,
            "val_loss_audit": val_loss,
            "val_accuracy_audit": val_acc,
            "epoch_time_s": ep_time,
            "selected_best": is_best,
        })
        mark = " *" if is_best else ""
        print(
            f"  Epoch {epoch}/{EPOCHS} | "
            f"Train Loss={train_loss:.4f} Acc={train_acc*100:.2f}% | "
            f"Dev Loss={dev_loss:.4f} Acc={dev_acc*100:.2f}% | "
            f"Val(audit) Acc={val_acc*100:.2f}% | {ep_time:.1f}s{mark}",
            flush=True,
        )

    total_ft_time = time.time() - t_ft_start
    history_df = pd.DataFrame(history_rows)
    history_df.to_csv(os.path.join(OUT_DIR, "training_history.csv"), index=False)
    print(f"\nFine-tuning complete in {total_ft_time:.1f}s. Best epoch={best_epoch} (Dev Acc={best_dev_acc*100:.2f}%)", flush=True)
    print(f"Saved checkpoint: {best_model_path} ({os.path.getsize(best_model_path)/1024/1024:.2f} MB)", flush=True)

    # ------------------------------------------------------------
    # 4. Reload best checkpoint & evaluate end-to-end softmax head
    # ------------------------------------------------------------
    model.load_state_dict(torch.load(best_model_path, map_location=device, weights_only=True))
    model = model.to(device)
    model.eval()

    _, _, val_logits, val_preds_idx, _, head_pred_time = eval_torch_model(model, val_loader, criterion, device)
    val_probs_head = softmax_2d(val_logits)
    y_val_cls = df_val["class"].values
    val_preds_head_cls = np.array([class_names[i] for i in val_preds_idx])

    head_res = compute_metrics_dict(
        "Fine-Tuned MobileNetV3 (Softmax Head)",
        y_val_cls,
        val_preds_head_cls,
        val_probs_head,
        class_names,
        total_ft_time,
        head_pred_time,
    )

    # ------------------------------------------------------------
    # 5. Extract 576-dim features from fine-tuned backbone
    # ------------------------------------------------------------
    print("\nExtracting 576-dim fine-tuned features...", flush=True)
    feature_extractor = nn.Sequential(
        model.features,
        model.avgpool,
        nn.Flatten(),
    ).to(device)
    feature_extractor.eval()

    X_train_ft = extract_features_torch(feature_extractor, full_train_loader, device).astype(np.float32)
    X_val_ft = extract_features_torch(feature_extractor, val_loader, device).astype(np.float32)
    feat_cols = [f"feat_{j}" for j in range(X_train_ft.shape[1])]

    ft_train_df = pd.concat(
        [df_train[["Image_ID", "class"]].reset_index(drop=True), pd.DataFrame(X_train_ft, columns=feat_cols)],
        axis=1,
    )
    ft_val_df = pd.concat(
        [df_val[["Image_ID", "class"]].reset_index(drop=True), pd.DataFrame(X_val_ft, columns=feat_cols)],
        axis=1,
    )
    ft_train_df.to_csv(os.path.join(OUT_DIR, "train_features.csv"), index=False)
    ft_val_df.to_csv(os.path.join(OUT_DIR, "validation_features.csv"), index=False)

    # ------------------------------------------------------------
    # 6. Run all 5 classifiers on BOTH default (frozen) & fine-tuned features
    # ------------------------------------------------------------
    print("\nEvaluating 5 classifiers on DEFAULT (frozen) MobileNetV3-Small features...", flush=True)
    def_train_df = pd.read_csv(os.path.join(DEFAULT_RUN_DIR, "train_features.csv"))
    def_val_df = pd.read_csv(os.path.join(DEFAULT_RUN_DIR, "validation_features.csv"))
    def_feat_cols = [c for c in def_train_df.columns if c.startswith("feat_")]
    X_train_def = def_train_df[def_feat_cols].values.astype(np.float32)
    y_train_def = def_train_df["class"].values
    X_val_def = def_val_df[def_feat_cols].values.astype(np.float32)
    y_val_def = def_val_df["class"].values

    df_def_res, def_details = run_all_classifiers(X_train_def, y_train_def, X_val_def, y_val_def, class_names)

    print("Evaluating 5 classifiers on FINE-TUNED MobileNetV3-Small features...", flush=True)
    y_train_ft = df_train["class"].values
    df_ft_res, ft_details = run_all_classifiers(
        X_train_ft,
        y_train_ft,
        X_val_ft,
        y_val_cls,
        class_names,
        save_jacobi_path=os.path.join(OUT_DIR, "jacobi_coefficients.json"),
    )

    # Save fine-tuned model comparison (including end-to-end softmax head)
    df_ft_full = pd.concat([pd.DataFrame([head_res["row"]]), df_ft_res], ignore_index=True)
    df_ft_full = df_ft_full.sort_values(by="Accuracy (%)", ascending=False).reset_index(drop=True)
    df_ft_full.to_csv(os.path.join(OUT_DIR, "model_comparison.csv"), index=False)

    # Build side-by-side comparison table
    comp_rows = []
    for _, ft_row in df_ft_res.iterrows():
        m = ft_row["Model"]
        def_row = df_def_res[df_def_res["Model"] == m].iloc[0]
        comp_rows.append({
            "Model": m,
            "Default Acc (%)": def_row["Accuracy (%)"],
            "Fine-Tuned Acc (%)": ft_row["Accuracy (%)"],
            "Acc Gain (%)": ft_row["Accuracy (%)"] - def_row["Accuracy (%)"],
            "Default Macro F1 (%)": def_row["Macro F1 (%)"],
            "Fine-Tuned Macro F1 (%)": ft_row["Macro F1 (%)"],
            "F1 Gain (%)": ft_row["Macro F1 (%)"] - def_row["Macro F1 (%)"],
            "Default RMSE": def_row["RMSE"],
            "Fine-Tuned RMSE": ft_row["RMSE"],
            "RMSE Delta": ft_row["RMSE"] - def_row["RMSE"],
            "Default Train (s)": def_row["Train Time (s)"],
            "Fine-Tuned Train (s)": ft_row["Train Time (s)"],
            "Default Val Pred (s)": def_row["Val Pred Time (s)"],
            "Fine-Tuned Val Pred (s)": ft_row["Val Pred Time (s)"],
        })
    comp_df = pd.DataFrame(comp_rows).sort_values(by="Fine-Tuned Acc (%)", ascending=False).reset_index(drop=True)
    comp_df.to_csv(os.path.join(OUT_DIR, "default_vs_finetuned_comparison.csv"), index=False)

    # Save detailed reports & confusion matrices
    all_details = {
        "metadata": {
            "crop": "cocoa",
            "class_names": class_names,
            "train_count": int(len(df_train)),
            "val_count": int(len(df_val)),
            "ft_train_count": int(len(ft_train_idx)),
            "ft_dev_count": int(len(ft_dev_idx)),
            "epochs": EPOCHS,
            "best_epoch": int(best_epoch),
            "best_dev_accuracy": float(best_dev_acc),
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "optimizer": "Adam",
            "device": str(device),
            "finetune_total_time_s": float(total_ft_time),
            "checkpoint_size_bytes": int(os.path.getsize(best_model_path)),
            "checkpoint_size_mb": float(os.path.getsize(best_model_path) / (1024 * 1024)),
        },
        "finetuned_softmax_head": head_res["detail"],
        "default_frozen_classifiers": def_details,
        "finetuned_classifiers": ft_details,
    }
    with open(os.path.join(OUT_DIR, "per_class_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(all_details, f, indent=2)

    # ------------------------------------------------------------
    # 7. Write Markdown summary report
    # ------------------------------------------------------------
    lines = [
        "# Cocoa: Fine-Tuned vs. Default (Frozen) MobileNetV3-Small Report",
        "",
        "## 1. Experiment Setup",
        f"- **Dataset**: Active Cocoa split (`{len(df_train)}` train / `{len(df_val)}` validation, 3 classes: `{', '.join(class_names)}`, zero overlap).",
        f"- **Zero-Leakage Checkpoint Selection**: Stratified 90/10 internal split of `train_split.csv` (`{len(ft_train_idx)}` `ft_train` / `{len(ft_dev_idx)}` `ft_dev`). `validation_split.csv` was **not** used for training or model selection.",
        f"- **Backbone & Training** (matching `TinyBayes-Assets/notebook2_v2.ipynb`): `mobilenet_v3_small(weights=DEFAULT)`, replaced `classifier[3]` with `Linear(1024, 3)`, `CrossEntropyLoss`, `Adam(lr={LEARNING_RATE})`, `batch_size={BATCH_SIZE}`, `epochs={EPOCHS}`, full-image `224x224` bilinear resize + ImageNet normalization.",
        f"- **Best Epoch**: Epoch **{best_epoch}** (`ft_dev` accuracy = **{best_dev_acc*100:.2f}%**).",
        f"- **Training Time**: **{total_ft_time:.1f} s** on `{device}`.",
        f"- **Fine-Tuned Checkpoint Size**: **{os.path.getsize(best_model_path)/(1024*1024):.2f} MB** (`.pth` state_dict).",
        "",
        "## 2. Training History",
        "",
        "| Epoch | Train Loss | Train Acc | Dev Loss (select) | Dev Acc (select) | Val Loss (audit) | Val Acc (audit) | Time (s) | Best |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in history_df.iterrows():
        lines.append(
            f"| {int(r['epoch'])} | {r['train_loss']:.4f} | {r['train_accuracy']*100:.2f}% | "
            f"{r['dev_loss']:.4f} | {r['dev_accuracy']*100:.2f}% | "
            f"{r['val_loss_audit']:.4f} | {r['val_accuracy_audit']*100:.2f}% | "
            f"{r['epoch_time_s']:.1f} | {'Yes' if r['selected_best'] else ''} |"
        )

    lines.extend([
        "",
        "## 3. Default (Frozen) vs. Fine-Tuned MobileNetV3-Small (5 Classifiers on 576-dim Features)",
        "",
        "| Model | Default Acc | Fine-Tuned Acc | Acc Gain | Default F1 | Fine-Tuned F1 | F1 Gain | Default RMSE | Fine-Tuned RMSE |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for _, r in comp_df.iterrows():
        lines.append(
            f"| {r['Model']} | {r['Default Acc (%)']:.2f}% | **{r['Fine-Tuned Acc (%)']:.2f}%** | "
            f"{r['Acc Gain (%)']:+.2f}% | {r['Default Macro F1 (%)']:.2f}% | {r['Fine-Tuned Macro F1 (%)']:.2f}% | "
            f"{r['F1 Gain (%)']:+.2f}% | {r['Default RMSE']:.4f} | {r['Fine-Tuned RMSE']:.4f} |"
        )

    hr = head_res["row"]
    lines.extend([
        "",
        "## 4. End-to-End Fine-Tuned MobileNetV3-Small Softmax Head",
        "",
        f"- **Accuracy**: **{hr['Accuracy (%)']:.2f}%**",
        f"- **Macro Precision**: {hr['Macro Precision (%)']:.2f}% | **Macro Recall**: {hr['Macro Recall (%)']:.2f}% | **Macro F1**: **{hr['Macro F1 (%)']:.2f}%**",
        f"- **RMSE**: **{hr['RMSE']:.4f}**",
        f"- **Val Inference Time** (all {len(df_val)} images): {hr['Val Pred Time (s)']:.2f} s",
        "",
        f"*Total script runtime: {time.time() - t_global:.1f} s*",
    ])

    report_path = os.path.join(OUT_DIR, "summary_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("\n" + "=" * 70, flush=True)
    print("FINAL COMPARISON (DEFAULT FROZEN vs FINE-TUNED MOBILENETV3-SMALL)", flush=True)
    print("=" * 70, flush=True)
    print(comp_df[["Model", "Default Acc (%)", "Fine-Tuned Acc (%)", "Acc Gain (%)", "Default Macro F1 (%)", "Fine-Tuned Macro F1 (%)", "Default RMSE", "Fine-Tuned RMSE"]].to_string(index=False), flush=True)
    print(f"\nEnd-to-End Softmax Head: Acc={hr['Accuracy (%)']:.2f}%, Macro F1={hr['Macro F1 (%)']:.2f}%, RMSE={hr['RMSE']:.4f}", flush=True)
    print(f"\nAll outputs saved to: {OUT_DIR}", flush=True)
    print(f"Total runtime: {time.time() - t_global:.1f}s", flush=True)


if __name__ == "__main__":
    main()
