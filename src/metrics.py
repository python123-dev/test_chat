from __future__ import annotations

import numpy as np


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-6) -> float:
    return float(np.mean(np.abs((y_true - y_pred) / (y_true + eps))) * 100)


def mase(
    y_true: np.ndarray, y_pred: np.ndarray, y_insample: np.ndarray, m: int = 1
) -> float:
    naive_forecast = y_insample[m:] - y_insample[:-m]
    scale = np.mean(np.abs(naive_forecast))
    if scale == 0:
        return float("inf")
    return float(np.mean(np.abs(y_true - y_pred)) / scale)
