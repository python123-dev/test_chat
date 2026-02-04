from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.data import DataConfig, generate_synthetic_series, train_val_test_split
from src.metrics import rmse


def rolling_sarimax(
    target: np.ndarray,
    exog: np.ndarray,
    train_size: int,
    horizon: int,
    seasonal_period: int,
) -> np.ndarray:
    forecasts = []
    for start in range(train_size, len(target) - horizon + 1, horizon):
        end = start + horizon
        model = SARIMAX(
            target[:start],
            exog=exog[:start],
            order=(1, 1, 1),
            seasonal_order=(1, 0, 1, seasonal_period),
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        results = model.fit(disp=False)
        forecast = results.forecast(steps=horizon, exog=exog[start:end])
        forecasts.append(forecast)
    return np.concatenate(forecasts)


def main() -> None:
    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    config = DataConfig()
    series = generate_synthetic_series(config)
    train_data, _, test_data = train_val_test_split(series)

    target_train = train_data[:, 0]
    target_test = test_data[:, 0]
    exog_train = train_data[:, 1:]
    exog_test = test_data[:, 1:]

    horizon = 12
    train_size = len(target_train)

    forecasts = rolling_sarimax(
        target=np.concatenate([target_train, target_test]),
        exog=np.concatenate([exog_train, exog_test]),
        train_size=train_size,
        horizon=horizon,
        seasonal_period=config.seasonal_periods[0],
    )

    target_eval = target_test[: len(forecasts)]
    test_rmse = rmse(target_eval, forecasts)

    metrics = {
        "model": "sarimax",
        "test_rmse": test_rmse,
        "horizon": horizon,
        "target_feature": 0,
    }

    (output_dir / "sarimax_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

    metrics_table = pd.DataFrame([metrics])
    metrics_table.to_csv(output_dir / "sarimax_metrics.csv", index=False)


if __name__ == "__main__":
    main()
