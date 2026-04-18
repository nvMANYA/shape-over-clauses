"""
evaluation.py
=============
Metrics, threshold selection, and evaluation utilities.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, precision_recall_curve,
)


def eval_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                 prob: np.ndarray = None) -> dict:
    """
    Compute classification metrics.

    Returns
    -------
    dict with keys: acc, prec, rec, f1, auc, pr_auc
    """
    return dict(
        acc    = accuracy_score(y_true, y_pred),
        prec   = precision_score(y_true, y_pred, zero_division=0),
        rec    = recall_score(y_true, y_pred, zero_division=0),
        f1     = f1_score(y_true, y_pred, zero_division=0),
        auc    = roc_auc_score(y_true, prob) if prob is not None else None,
        pr_auc = average_precision_score(y_true, prob) if prob is not None else None,
    )


def choose_threshold_f1(y_true: np.ndarray, prob: np.ndarray,
                         min_precision: float = 0.45) -> float:
    """
    Pick threshold that maximises F1 subject to a minimum precision floor.
    """
    p, r, t = precision_recall_curve(y_true, prob)
    if len(t) == 0:
        return 0.5
    f1 = 2 * p[:-1] * r[:-1] / (p[:-1] + r[:-1] + 1e-12)
    valid = np.where(p[:-1] >= min_precision)[0]
    idx = valid[np.argmax(f1[valid])] if len(valid) else int(np.argmax(f1))
    return float(t[idx])


def choose_threshold_accuracy(y_true: np.ndarray, prob: np.ndarray,
                               n_steps: int = 181) -> float:
    """
    Pick threshold that maximises raw accuracy.
    Sweeps n_steps thresholds between 0.05 and 0.95.
    """
    thresholds = np.linspace(0.05, 0.95, n_steps)
    accs = [accuracy_score(y_true, (prob >= t).astype(int)) for t in thresholds]
    return float(thresholds[np.argmax(accs)])


def print_results_table(m_ebm: dict, m_tm: dict) -> None:
    """Print side-by-side EBM vs TM results table."""
    print("\n" + "=" * 60)
    print("RESULTS — Credit Card Default Prediction")
    print("=" * 60)
    print(f"  {'Metric':<15} {'EBM (full)':>12}  {'TM (2K sub)':>13}")
    print("-" * 60)
    for key, lbl in [
        ("acc", "Accuracy"), ("prec", "Precision"),
        ("rec", "Recall"),   ("f1", "F1 Score"),
    ]:
        print(f"  {lbl:<15} {m_ebm[key]:>12.4f}  {m_tm[key]:>13.4f}")
    print(f"  {'ROC-AUC':<15} {m_ebm['auc']:>12.4f}  {m_tm['auc']:>13.4f}*")
    print(f"  {'PR-AUC':<15} {m_ebm['pr_auc']:>12.4f}  {'N/A (hard)':>13}")
    print("  * TM AUC uses normalized vote-count (not calibrated probability)")
    print("=" * 60)
    print(
        f"\n  EBM lift over TM: "
        f"Acc={( m_ebm['acc'] - m_tm['acc']) * 100:+.2f}pp  "
        f"F1={(m_ebm['f1'] - m_tm['f1']) * 100:+.2f}pp  "
        f"AUC={(m_ebm['auc'] - m_tm['auc']):+.4f}"
    )
