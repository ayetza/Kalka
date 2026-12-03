"""Métricas, intervalos de confianza (bootstrap) y prueba de McNemar."""
from __future__ import annotations

import numpy as np
from scipy.stats import binomtest, chi2
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

# Valores reportados por el paper (tabla 4) para comparar.
PAPER_REPORTED = {"accuracy": 0.8204, "precision": 0.8022, "recall": 0.8532, "f1": 0.8269}


def metrics(y: np.ndarray, pred: np.ndarray, proba: np.ndarray | None = None) -> dict[str, float]:
    """Exactitud, precisión, recall, F1 y matriz de confusión. Con `proba`, también ROC-AUC y Brier."""
    out = {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
    }
    if proba is not None:
        out["roc_auc"] = roc_auc_score(y, proba)
        out["brier"] = brier_score_loss(y, proba)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    out.update({"tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)})
    return {k: (float(v) if not isinstance(v, int) else v) for k, v in out.items()}


def bootstrap_ci(y, pred, metric=f1_score, n_boot: int = 1000, alpha: float = 0.05, seed: int = 42) -> tuple[float, float]:
    """Percentiles de `metric` sobre remuestras con reemplazo. Por defecto, F1 al 95 %."""
    rng = np.random.default_rng(seed)
    n = len(y)
    stats = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        stats[b] = metric(y[idx], pred[idx])
    return float(np.quantile(stats, alpha / 2)), float(np.quantile(stats, 1 - alpha / 2))


def mcnemar(y, pred_a, pred_b) -> dict[str, float]:
    """¿A y B se equivocan en proporciones distintas? b = A acierta y B falla; c = al revés."""
    a_ok, b_ok = pred_a == y, pred_b == y
    b = int(np.sum(a_ok & ~b_ok))
    c = int(np.sum(~a_ok & b_ok))
    if b + c == 0:
        return {"b": b, "c": c, "statistic": 0.0, "p_value": 1.0, "method": "sin desacuerdos"}
    if b + c < 25:
        p = binomtest(b, b + c, 0.5).pvalue
        return {"b": b, "c": c, "statistic": float(min(b, c)), "p_value": float(p), "method": "exacta (binomial)"}
    stat = (abs(b - c) - 1) ** 2 / (b + c)
    return {"b": b, "c": c, "statistic": float(stat), "p_value": float(chi2.sf(stat, 1)), "method": "chi² con corrección"}
