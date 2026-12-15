# TDAM Solar Wind Forecasting

A PyTorch project for forecasting 24-hour solar wind speed using NASA OMNI2 data, SDO/AIA coronal hole observations, and ICME event records. The repository implements and compares two TDAM variants:

- **TDAM-GRU**: two-dimensional temporal and feature attention followed by a GRU.
- **TDAM-TCN**: the same attention mechanism with a dilated causal TCN backbone and an autoregressive speed shortcut.

## Project Overview

The pipeline downloads or uses cached solar-terrestrial data, prepares hourly aligned datasets, creates 96-hour lookback windows, and evaluates 24-hour forecasts against a 24-hour persistence baseline.

The main inputs are:

- OMNI2 solar wind speed, density, temperature, magnetic field, and pressure.
- SDO/AIA 131 Å coronal hole proxies.
- Richardson and Cane ICME binary event indicators.

Data from 2017 is split chronologically into training, validation, and test periods. Training and validation use different parts of the year, while the test period is held out for final evaluation.

## Project Structure

- `src/fetch/` - downloads and parses OMNI2, SDO/AIA, and ICME data.
- `src/preprocess/` - cleans data, builds lagged windows, scales features, and creates splits.
- `src/models/` - TDAM-GRU and TDAM-TCN implementations.
- `src/train.py` - model training and checkpoint generation.
- `src/evaluate.py` - test metrics, predictions, and attention plots.
- `configs/config.yaml` - paths, data windows, preprocessing, model, and training settings.
- `checkpoints/` - saved model weights.
- `reports/` - metrics, prediction CSVs, histories, and plots.

## Requirements

- Python 3.11+
- PyTorch
- NumPy, pandas, SciPy, scikit-learn
- Astropy, drms, PyYAML, Matplotlib
- `uv` for environment and dependency management

Dependencies are defined in `pyproject.toml` and `uv.lock`.

## Setup

```powershell
uv sync
```

## Running the Pipeline

Adjust paths and data ranges in `configs/config.yaml`, then run:

```powershell
# Download/refresh source datasets
uv run python -m src.fetch.omni_fetcher
uv run python -m src.fetch.sdo_fetcher
uv run python -m src.fetch.icme_fetcher

# Build processed training, validation, and test arrays
uv run python -m src.preprocess.dataset_builder

# Train TDAM-GRU
uv run python -m src.train --model tdam

# Or train TDAM-TCN
uv run python -m src.train --model tdam_tcn

# Evaluate a trained model
uv run python -m src.evaluate --model tdam
uv run python -m src.evaluate --model tdam_tcn
```

## Outputs

Training produces best-model checkpoints in `checkpoints/` and training histories in `reports/`. Evaluation reports RMSE, MAE, bias, Pearson correlation, persistence-baseline comparisons, prediction CSVs, forecast plots, and attention profiles.
