from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class DataConfig:
    n_steps: int = 2000
    n_features: int = 3
    seed: int = 42
    seasonal_periods: tuple[int, int] = (24, 168)


def generate_synthetic_series(config: DataConfig) -> np.ndarray:
    rng = np.random.default_rng(config.seed)
    time = np.arange(config.n_steps)

    series = []
    for feature_idx in range(config.n_features):
        trend = 0.001 * (feature_idx + 1) * time
        seasonality = (
            0.5 * np.sin(2 * np.pi * time / config.seasonal_periods[0])
            + 0.3 * np.sin(2 * np.pi * time / config.seasonal_periods[1])
        )
        regime_shift = np.where(time > config.n_steps * 0.6, 0.4, 0.0)
        noise = rng.normal(0, 0.2 + 0.05 * feature_idx, size=config.n_steps)
        series.append(trend + seasonality + regime_shift + noise)

    return np.stack(series, axis=1)


def train_val_test_split(
    data: np.ndarray, train_frac: float = 0.7, val_frac: float = 0.15
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_steps = data.shape[0]
    train_end = int(n_steps * train_frac)
    val_end = int(n_steps * (train_frac + val_frac))
    return data[:train_end], data[train_end:val_end], data[val_end:]


def create_windows(
    data: np.ndarray, input_length: int, horizon: int
) -> tuple[np.ndarray, np.ndarray]:
    features = []
    targets = []
    for idx in range(len(data) - input_length - horizon + 1):
        window = data[idx : idx + input_length]
        target = data[idx + input_length : idx + input_length + horizon]
        features.append(window)
        targets.append(target)
    return np.array(features), np.array(targets)
