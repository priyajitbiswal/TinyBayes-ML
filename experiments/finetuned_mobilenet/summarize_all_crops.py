"""Aggregate all 5 crops' fine-tuned vs. default MobileNetV3-Small results."""

import json
import os
import pandas as pd

BASE_DIR = r"c:\Users\priya\Downloads\ok\TinyBayes-ML\experiments\finetuned_mobilenet"
CROPS = ["cocoa", "cotton", "potato", "rice", "tomato"]
MODELS = [
    "Jacobi-DMR",
    "Support Vector Machine",
    "Ridge Classifier",
    "Logistic Regression",
    "Random Forest",
]


def main():
    long_rows = []
    headline_rows = []
    meta_rows = []

    for crop in CROPS:
        cdir = os.path.join(BASE_DIR, crop)
        comp = pd.read_csv(os.path.join(cdir, "default_vs_finetuned_comparison.csv"))
        with open(os.path.join(cdir, "per_class_metrics.json"), "r", encoding="utf-8") as f:
            det = json.load(f)
        meta = det["metadata"]
        head = det["finetuned_softmax_head"]

        meta_rows.append({
            "Crop": crop.title(),
            "Classes": len(meta["class_names"]),
            "Train": meta["train_count"],
            "Val": meta["val_count"],
            "Best Epoch": meta["best_epoch"],
            "Epochs": meta["epochs"],
            "Dev Acc (%)": meta["best_dev_accuracy"] * 100.0,
            "Train Time (s)": meta["finetune_total_time_s"],
            "Checkpoint (MB)": meta["checkpoint_size_mb"],
        })

        for _, r in comp.iterrows():
            long_rows.append({"Crop": crop.title(), **r.to_dict()})

        j = comp[comp["Model"] == "Jacobi-DMR"].iloc[0]
        s = comp[comp["Model"] == "Support Vector Machine"].iloc[0]
        rf = comp[comp["Model"] == "Random Forest"].iloc[0]
        rg = comp[comp["Model"] == "Ridge Classifier"].iloc[0]
        lr = comp[comp["Model"] == "Logistic Regression"].iloc[0]

        headline_rows.append({
            "Crop": crop.title(),
            "Classes": len(meta["class_names"]),
            "Best Ep": meta["best_epoch"],
            "Def Jacobi (%)": j["Default Acc (%)"],
            "FT Jacobi (%)": j["Fine-Tuned Acc (%)"],
            "Jacobi Gain (%)": j["Acc Gain (%)"],
            "FT Softmax Head (%)": head["accuracy"] * 100.0,
            "Def SVM (%)": s["Default Acc (%)"],
            "FT SVM (%)": s["Fine-Tuned Acc (%)"],
            "Def Ridge (%)": rg["Default Acc (%)"],
            "FT Ridge (%)": rg["Fine-Tuned Acc (%)"],
            "Def LogReg (%)": lr["Default Acc (%)"],
            "FT LogReg (%)": lr["Fine-Tuned Acc (%)"],
            "Def RF (%)": rf["Default Acc (%)"],
            "FT RF (%)": rf["Fine-Tuned Acc (%)"],
            "Def Jacobi RMSE": j["Default RMSE"],
            "FT Jacobi RMSE": j["Fine-Tuned RMSE"],
            "FT Time (s)": meta["finetune_total_time_s"],
        })

    long_df = pd.DataFrame(long_rows)
    head_df = pd.DataFrame(headline_rows)
    meta_df = pd.DataFrame(meta_rows)

    long_df.to_csv(os.path.join(BASE_DIR, "all_crops_detailed_comparison.csv"), index=False)
    head_df.to_csv(os.path.join(BASE_DIR, "all_crops_comparison.csv"), index=False)

    # Macro averages per model
    macro_rows = []
    for m in MODELS:
        sub = long_df[long_df["Model"] == m]
        macro_rows.append({
            "Model": m,
            "Default Acc (%)": sub["Default Acc (%)"].mean(),
            "Fine-Tuned Acc (%)": sub["Fine-Tuned Acc (%)"].mean(),
            "Acc Gain (%)": sub["Acc Gain (%)"].mean(),
            "Default Macro F1 (%)": sub["Default Macro F1 (%)"].mean(),
            "Fine-Tuned Macro F1 (%)": sub["Fine-Tuned Macro F1 (%)"].mean(),
            "F1 Gain (%)": sub["F1 Gain (%)"].mean(),
            "Default RMSE": sub["Default RMSE"].mean(),
            "Fine-Tuned RMSE": sub["Fine-Tuned RMSE"].mean(),
        })
    macro_df = pd.DataFrame(macro_rows).sort_values(by="Fine-Tuned Acc (%)", ascending=False).reset_index(drop=True)
    macro_df.to_csv(os.path.join(BASE_DIR, "all_crops_macro_average.csv"), index=False)

    avg_softmax = head_df["FT Softmax Head (%)"].mean()
    total_ckpt_mb = meta_df["Checkpoint (MB)"].sum()

    lines = [
        "# All 5 Crops: Fine-Tuned vs. Default (Frozen) MobileNetV3-Small Report",
        "",
        "## 1. Per-Crop Training Summary",
        "",
        "| Crop | Classes | Train | Val | Best Epoch | Dev Acc | Train Time (s) | Checkpoint Size |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in meta_df.iterrows():
        lines.append(
            f"| **{r['Crop']}** | {int(r['Classes'])} | {int(r['Train'])} | {int(r['Val'])} | "
            f"{int(r['Best Epoch'])}/{int(r['Epochs'])} | {r['Dev Acc (%)']:.2f}% | "
            f"{r['Train Time (s)']:.1f} s | {r['Checkpoint (MB)']:.2f} MB |"
        )
    lines.append(f"| **Total / Avg** | **27** | **13,148** | **3,290** | — | **{meta_df['Dev Acc (%)'].mean():.2f}%** | **{meta_df['Train Time (s)'].sum():.1f} s** | **{total_ckpt_mb:.2f} MB** |")

    lines.extend([
        "",
        "## 2. Jacobi-DMR & Softmax Head Cross-Crop Accuracy",
        "",
        "| Crop | Default Jacobi | **Fine-Tuned Jacobi** | Gain | **FT Softmax Head** | Default Jacobi RMSE | **FT Jacobi RMSE** |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for _, r in head_df.iterrows():
        lines.append(
            f"| **{r['Crop']}** | {r['Def Jacobi (%)']:.2f}% | **{r['FT Jacobi (%)']:.2f}%** | "
            f"**{r['Jacobi Gain (%)']:+.2f}%** | {r['FT Softmax Head (%)']:.2f}% | "
            f"{r['Def Jacobi RMSE']:.4f} | **{r['FT Jacobi RMSE']:.4f}** |"
        )
    lines.append(
        f"| **Macro Avg** | **{head_df['Def Jacobi (%)'].mean():.2f}%** | "
        f"**{head_df['FT Jacobi (%)'].mean():.2f}%** | "
        f"**{head_df['Jacobi Gain (%)'].mean():+.2f}%** | "
        f"**{avg_softmax:.2f}%** | "
        f"**{head_df['Def Jacobi RMSE'].mean():.4f}** | "
        f"**{head_df['FT Jacobi RMSE'].mean():.4f}** |"
    )

    lines.extend([
        "",
        "## 3. Macro-Average Across All 5 Crops by Classifier",
        "",
        "| Model | Default Acc | **Fine-Tuned Acc** | Gain | Default F1 | **Fine-Tuned F1** | F1 Gain | Default RMSE | **FT RMSE** |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for _, r in macro_df.iterrows():
        lines.append(
            f"| {r['Model']} | {r['Default Acc (%)']:.2f}% | **{r['Fine-Tuned Acc (%)']:.2f}%** | "
            f"**{r['Acc Gain (%)']:+.2f}%** | {r['Default Macro F1 (%)']:.2f}% | "
            f"**{r['Fine-Tuned Macro F1 (%)']:.2f}%** | {r['F1 Gain (%)']:+.2f}% | "
            f"{r['Default RMSE']:.4f} | **{r['Fine-Tuned RMSE']:.4f}** |"
        )

    lines.extend([
        "",
        "## 4. Full Per-Crop Accuracy Table (Default → Fine-Tuned)",
        "",
        "| Crop | SVM (RBF) | Ridge | Logistic Regression | Random Forest | **Jacobi-DMR** | Softmax Head |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for _, r in head_df.iterrows():
        lines.append(
            f"| **{r['Crop']}** | {r['Def SVM (%)']:.2f}% → **{r['FT SVM (%)']:.2f}%** | "
            f"{r['Def Ridge (%)']:.2f}% → **{r['FT Ridge (%)']:.2f}%** | "
            f"{r['Def LogReg (%)']:.2f}% → **{r['FT LogReg (%)']:.2f}%** | "
            f"{r['Def RF (%)']:.2f}% → **{r['FT RF (%)']:.2f}%** | "
            f"{r['Def Jacobi (%)']:.2f}% → **{r['FT Jacobi (%)']:.2f}%** | "
            f"**{r['FT Softmax Head (%)']:.2f}%** |"
        )

    report_path = os.path.join(BASE_DIR, "all_crops_summary_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("\n".join(lines))


if __name__ == "__main__":
    main()
