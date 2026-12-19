from __future__ import annotations

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score


def spearman(pred: np.ndarray, true: np.ndarray) -> float:
    if len(pred) < 3:
        return float("nan")
    r = spearmanr(pred, true)[0]
    return 0.0 if np.isnan(r) else float(r)


def pearson(pred: np.ndarray, true: np.ndarray) -> float:
    if len(pred) < 3:
        return float("nan")
    return float(pearsonr(pred, true)[0])


def mae(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.mean(np.abs(pred - true)))

def mse(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.mean((pred - true) ** 2))

def rmse(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.sqrt(mse(pred, true)))


def auroc(pred: np.ndarray, true: np.ndarray, threshold: float) -> float:
    """AUROC of the predicted Dice for separating true Dice >= threshold from below."""
    y = (true >= threshold).astype(int)
    if y.sum() in (0, len(y)):
        return float("nan")
    return float(roc_auc_score(y, pred))


def summary(pred: np.ndarray, true: np.ndarray) -> dict:
    return {
        "n": int(len(pred)),
        "pearson": pearson(pred, true),
        "spearman": spearman(pred, true),
        "mae": mae(pred, true),
        "mse": mse(pred, true),
        "rmse": rmse(pred, true),
        "auroc_0.7": auroc(pred, true, 0.7),
        "auroc_0.8": auroc(pred, true, 0.8),
        "auroc_0.9": auroc(pred, true, 0.9),
    }
