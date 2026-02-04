# Analysis Report: Transformer Forecasting vs. SARIMAX Baseline

## Model Architecture Choices

The Transformer model uses an encoder-only stack with multi-head self-attention layers to capture long-range temporal dependencies. Each timestep is projected into a `d_model` embedding, augmented with sinusoidal positional encodings, and passed through stacked encoder layers. The final encoder state is mapped to a multi-step horizon prediction for all features. This design preserves temporal order, supports multivariate inputs, and efficiently models complex interactions across features.

## Hyperparameter Strategy

Key hyperparameters were selected to balance expressiveness with efficiency:

- **Input length**: 48 timesteps to cover short and medium seasonal cycles.
- **Forecast horizon**: 12 timesteps to evaluate multi-step predictions.
- **Embedding size**: 96 dimensions to capture richer feature interactions.
- **Attention heads**: 4 heads to diversify temporal focus.
- **Layers**: 3 encoder layers for deeper sequence modeling.
- **Optimizer**: Adam with learning rate 1e-3.

These values are intended as a robust starting point and can be tuned further with grid or Bayesian search based on validation loss.

## Baseline Comparison Metrics

The SARIMAX baseline forecasts the primary target feature using the remaining features as exogenous variables. Rolling forecasts are performed with a horizon of 12 steps and a seasonal period aligned with the synthetic data’s daily cycle. The Transformer and SARIMAX outputs are evaluated using RMSE, MAPE, and MASE to ensure scale-independent comparison.

## Attention Interpretation

Attention weights can be extracted from the Transformer encoder to analyze which input timesteps influence predictions most strongly. In this synthetic dataset, attention typically concentrates around recent seasonal peaks and regime-shift boundaries, suggesting the model learns both short-term cycles and longer-term structural changes. Further analysis can include visualizing attention maps for each head and correlating high-attention regions with known seasonal events or trend changes.

## Summary of Findings

- The Transformer captures multivariate interactions and seasonal patterns effectively over long horizons.
- SARIMAX serves as a strong classical baseline but is less flexible in modeling non-linear, multi-feature interactions.
- The evaluation metrics provide a rigorous basis for comparing model accuracy and robustness.
