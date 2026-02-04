from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.data import DataConfig, create_windows, generate_synthetic_series, train_val_test_split
from src.metrics import mase, mape, rmse


def main() -> None:
    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    config = DataConfig()
    series = generate_synthetic_series(config)
    train_data, _, test_data = train_val_test_split(series)

    input_length = 48
    horizon = 12
    x_test, y_test = create_windows(test_data, input_length, horizon)

    transformer_metrics_path = output_dir / "transformer_metrics.json"
    transformer_preds_path = output_dir / "transformer_predictions.npy"

    if transformer_preds_path.exists():
        transformer_preds = np.load(transformer_preds_path)
    else:
        transformer_metrics = json.loads(transformer_metrics_path.read_text())
        raise FileNotFoundError(
            "Run src/train_transformer.py first to generate transformer predictions. "
            f"Loaded metrics for {transformer_metrics['model']}."
        )

    target_test = y_test[:, :, 0].reshape(-1)
    pred_test = transformer_preds[:, :, 0].reshape(-1)
    insample = train_data[:, 0]

    metrics = {
        "model": "transformer",
        "rmse": rmse(target_test, pred_test),
        "mape": mape(target_test, pred_test),
        "mase": mase(target_test, pred_test, insample, m=1),
    }

    (output_dir / "transformer_eval.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
