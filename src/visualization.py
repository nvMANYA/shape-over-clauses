"""
visualization.py
================
All plotting functions for the EBM vs TM benchmark.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, confusion_matrix
from sklearn.inspection import permutation_importance

SEED = 42


def plot_eda(df, target_col, col_age, col_limit, col_pay0, col_edu,
             col_bill1, col_payamt1, source_label, save_path=None):
    """6-panel EDA overview for the credit card dataset."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(f"Credit Card Dataset EDA  [source: {source_label}]",
                 fontsize=15, fontweight="bold")

    counts = df[target_col].value_counts().sort_index()
    axes[0, 0].bar(["No Default", "Default"], counts.values,
                   color=["#1565C0", "#C62828"], alpha=0.85, edgecolor="white")
    axes[0, 0].set_title("Class Distribution")
    axes[0, 0].set_ylabel("Count")
    for i, v in enumerate(counts.values):
        axes[0, 0].text(i, v + counts.max() * 0.01, f"{v:,}", ha="center", fontweight="bold")

    if col_age:
        for lbl, name, clr in [(0, "No Default", "#1565C0"), (1, "Default", "#C62828")]:
            axes[0, 1].hist(df.loc[df[target_col] == lbl, col_age],
                            bins=25, alpha=0.55, color=clr, label=name, density=True)
        axes[0, 1].set_title("Age Distribution")
        axes[0, 1].legend()

    if col_limit:
        data_bp = [df.loc[df[target_col] == 0, col_limit].values,
                   df.loc[df[target_col] == 1, col_limit].values]
        bp = axes[0, 2].boxplot(data_bp, labels=["No Default", "Default"],
                                patch_artist=True, medianprops=dict(color="white", linewidth=2))
        for patch, clr in zip(bp["boxes"], ["#1565C0", "#C62828"]):
            patch.set_facecolor(clr)
            patch.set_alpha(0.7)
        axes[0, 2].set_title("Credit Limit by Default Status")

    if col_pay0:
        pay_dr = df.groupby(col_pay0)[target_col].mean().reset_index()
        axes[1, 0].bar(pay_dr[col_pay0].astype(str), pay_dr[target_col],
                       color="#7B1FA2", alpha=0.80)
        axes[1, 0].set_title(f"Default Rate by Payment Status ({col_pay0})")
        axes[1, 0].tick_params(axis="x", rotation=45)

    if col_edu:
        edu_dr = df.groupby(col_edu)[target_col].mean()
        axes[1, 1].bar(edu_dr.index.astype(str), edu_dr.values, color="#E65100", alpha=0.80)
        axes[1, 1].set_title("Default Rate by Education Level")

    corr_cols = [c for c in [col_limit, col_age, col_pay0, col_bill1, col_payamt1, target_col] if c]
    sns.heatmap(df[corr_cols].astype(float).corr(), ax=axes[1, 2],
                annot=True, fmt=".2f", cmap="coolwarm", center=0,
                square=True, annot_kws={"size": 9})
    axes[1, 2].set_title("Correlation Heatmap")
    axes[1, 2].tick_params(axis="x", rotation=30)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_ebm_contributions(pipe, X_df, y_ser, sample_indices, th,
                           source_label, top_n=12, save_path=None):
    """Per-sample EBM feature contribution bars."""
    n_plots = len(sample_indices)
    fig, axes = plt.subplots(1, n_plots, figsize=(6 * n_plots, 7))
    if n_plots == 1:
        axes = [axes]
    x_mean = X_df.mean()

    for ax, idx in zip(axes, sample_indices):
        x_row = X_df.iloc[idx].copy()
        true_lbl = int(y_ser.iloc[idx])
        base_p = pipe.predict_proba(x_row.to_frame().T)[0, 1]
        predicted = int(base_p >= th)

        contribs = {}
        for feat in X_df.columns[:top_n].tolist():
            x_masked = x_row.copy()
            x_masked[feat] = x_mean[feat]
            contribs[feat] = base_p - pipe.predict_proba(x_masked.to_frame().T)[0, 1]

        s = pd.Series(contribs).sort_values()
        colors = ["#C62828" if v > 0 else "#1565C0" for v in s.values]
        ax.barh(s.index, s.values, color=colors, alpha=0.85, edgecolor="white")
        ax.axvline(0, color="black", lw=1.0, linestyle="--")
        ax.set_xlabel("Contribution to P(Default)", fontsize=10)
        status = "✓ Correct" if predicted == true_lbl else "✗ Wrong"
        ax.set_title(f"Sample #{idx}  ({status})\nTrue={true_lbl}  "
                     f"Pred={predicted}  P(Default)={base_p:.3f}", fontsize=10)

    fig.suptitle(f"EBM / GAM — Local Feature Contributions  [source: {source_label}]\n"
                 "Red = increases default risk  |  Blue = decreases default risk",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_model_comparison(results, source_label, save_path=None):
    """4-panel horizontal bar chart comparing all models."""
    model_names = list(results.keys())
    accs    = [results[m]["acc"] for m in model_names]
    f1s     = [results[m]["f1"]  for m in model_names]
    aucs    = [results[m]["auc"]    if results[m]["auc"]    else 0 for m in model_names]
    pr_aucs = [results[m]["pr_auc"] if results[m]["pr_auc"] else 0 for m in model_names]

    palette = plt.cm.Set2(np.linspace(0, 1, len(model_names)))
    fig, axes = plt.subplots(1, 4, figsize=(28, 7))
    fig.suptitle(f"Model Comparison — Credit Card Default  [source: {source_label}]",
                 fontsize=15, fontweight="bold")

    for ax, vals, lbl in zip(axes,
                              [accs, f1s, aucs, pr_aucs],
                              ["Test Accuracy", "F1 Score", "ROC-AUC", "PR-AUC"]):
        bars = ax.barh(model_names, vals, color=palette, alpha=0.88, edgecolor="white")
        ax.set_xlim(0, 1.15)
        ax.set_xlabel(lbl, fontsize=12)
        ax.set_title(lbl, fontsize=13, fontweight="bold")
        for bar, v in zip(bars, vals):
            ax.text(v + 0.01, bar.get_y() + bar.get_height() / 2,
                    f"{v:.3f}", va="center", fontsize=9)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_roc_and_confusion(results, y_test, y_tm_test, source_label, save_path=None):
    """ROC curves for all models + confusion matrix for best model."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    for name, res in results.items():
        if res["prob"] is not None:
            y_true_roc = y_test if name != "Tsetlin Machine (TM)" else y_tm_test
            fpr, tpr, _ = roc_curve(y_true_roc, res["prob"])
            lw = 3 if "EBM" in name else (2 if "TM" in name else 1.5)
            ls = "-" if "EBM" in name else ("--" if "TM" in name else "-")
            axes[0].plot(fpr, tpr, label=f"{name} (AUC={res['auc']:.3f})",
                         linewidth=lw, linestyle=ls)

    axes[0].plot([0, 1], [0, 1], "k:", lw=1, label="Random (0.500)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title(f"ROC Curves — All Models  [source: {source_label}]")
    axes[0].legend(fontsize=8)

    best_name = max(
        (k for k in results if results[k]["auc"] is not None),
        key=lambda k: results[k]["auc"],
    )
    y_cm = y_test if best_name != "Tsetlin Machine (TM)" else y_tm_test
    cm = confusion_matrix(y_cm, results[best_name]["pred"])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[1],
                xticklabels=["Pred: No Default", "Pred: Default"],
                yticklabels=["True: No Default", "True: Default"])
    axes[1].set_title(f"Confusion Matrix — {best_name}")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
