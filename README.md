# Advanced Time Series Forecasting with Attention-Based Transformers

This project implements a full Transformer-based forecasting pipeline for multivariate time series data. It includes:

- Synthetic multivariate dataset generation with trend, seasonality, and noise.
- A Transformer encoder model customized for temporal inputs.
- A classical SARIMAX baseline for comparison.
- Metrics for out-of-sample evaluation (MASE, RMSE, MAPE).
- A written analysis report summarizing modeling choices and findings.

## Project Structure

```
.
├── README.md
├── reports
│   └── analysis_report.md
├── requirements.txt
└── src
    ├── __init__.py
    ├── baseline_sarimax.py
    ├── data.py
    ├── evaluate.py
    ├── metrics.py
    ├── model.py
    └── train_transformer.py
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Generate data, train the Transformer, and evaluate:

```bash
python -m src.train_transformer
python -m src.baseline_sarimax
python -m src.evaluate
```

Each script saves metrics to `outputs/` and logs summary statistics to the terminal.
