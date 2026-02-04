from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from src.data import DataConfig, create_windows, generate_synthetic_series, train_val_test_split
from src.metrics import rmse
from src.model import TimeSeriesTransformer


def train(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    losses = []
    for batch_x, batch_y in loader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)
        optimizer.zero_grad()
        preds = model(batch_x)
        loss = nn.functional.mse_loss(preds, batch_y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return float(np.mean(losses))


def validate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    losses = []
    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            preds = model(batch_x)
            loss = nn.functional.mse_loss(preds, batch_y)
            losses.append(loss.item())
    return float(np.mean(losses))


def main() -> None:
    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    config = DataConfig()
    series = generate_synthetic_series(config)
    train_data, val_data, test_data = train_val_test_split(series)

    input_length = 48
    horizon = 12
    batch_size = 64

    x_train, y_train = create_windows(train_data, input_length, horizon)
    x_val, y_val = create_windows(val_data, input_length, horizon)
    x_test, y_test = create_windows(test_data, input_length, horizon)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TimeSeriesTransformer(
        n_features=config.n_features,
        d_model=96,
        n_heads=4,
        num_layers=3,
        dropout=0.1,
        horizon=horizon,
    ).to(device)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train).float(), torch.from_numpy(y_train).float()),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_val).float(), torch.from_numpy(y_val).float()),
        batch_size=batch_size,
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    best_val = float("inf")
    history = []
    for epoch in tqdm(range(10), desc="Training Transformer"):
        train_loss = train(model, train_loader, optimizer, device)
        val_loss = validate(model, val_loader, device)
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss})
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), output_dir / "transformer.pt")

    model.load_state_dict(torch.load(output_dir / "transformer.pt", map_location=device))
    model.eval()
    with torch.no_grad():
        preds = model(torch.from_numpy(x_test).float().to(device)).cpu().numpy()

    test_rmse = rmse(y_test, preds)

    metrics = {
        "model": "transformer",
        "test_rmse": test_rmse,
        "input_length": input_length,
        "horizon": horizon,
        "n_features": config.n_features,
    }

    (output_dir / "transformer_metrics.json").write_text(json.dumps(metrics, indent=2))
    (output_dir / "transformer_history.json").write_text(json.dumps(history, indent=2))
    np.save(output_dir / "transformer_predictions.npy", preds)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
