from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from scipy.stats import pearsonr
from torch.utils.data import DataLoader, TensorDataset

from src.models.tdam import TDAM

FEATURE_NAMES = [
    "speed",
    "coronal_hole",
    "density",
    "temperature",
    "sigma_B",
    "pressure",
    "icme",
]


def load_config(config_path: str | Path = "configs/config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute physical-unit RMSE, MAE, Bias, and Pearson correlation r."""
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    bias = float(np.mean(err))
    r_val, p_val = pearsonr(y_true, y_pred)
    return {
        "rmse_kms": rmse,
        "mae_kms": mae,
        "bias_kms": bias,
        "pearson_r": float(r_val),
        "pearson_p_value": float(p_val),
        "n_samples": int(len(y_true)),
    }


def evaluate_model(cfg: dict) -> None:
    paths = cfg["paths"]
    prep_cfg = cfg["preprocessing"]
    train_cfg = cfg["training"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    processed_dir = Path(paths["processed_dir"])
    ckpt_path = Path(paths.get("checkpoints_dir", "checkpoints")) / "tdam_best.pt"
    reports_dir = Path(paths.get("reports_dir", "reports"))
    reports_dir.mkdir(parents=True, exist_ok=True)

    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found at {ckpt_path}. Run `uv run python -m src.train` first."
        )

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_cfg = checkpoint.get("model_config", cfg["model"])

    model = TDAM(
        input_features=int(model_cfg.get("input_features", 7)),
        latent_channels=int(model_cfg.get("latent_channels", 3)),
        gru_hidden_size=int(model_cfg.get("gru_hidden_size", 32)),
        seq_len=int(prep_cfg.get("sequence_length", 96)),
        dropout=float(model_cfg.get("dropout", 0.0)),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    data = np.load(processed_dir / "tdam_2017_splits.npz", allow_pickle=True)
    scalers = joblib.load(processed_dir / "scalers.joblib")
    scaler_X = scalers["scaler_X"]
    scaler_y = scalers["scaler_y"]

    test_dataset = TensorDataset(torch.from_numpy(data["X_test"]))
    test_loader = DataLoader(
        test_dataset,
        batch_size=int(train_cfg.get("batch_size", 64)),
        shuffle=False,
    )

    preds_scaled = []
    time_attn_all = []
    feat_attn_all = []

    with torch.no_grad():
        for (xb,) in test_loader:
            xb = xb.to(device)
            pred, attn = model(xb, return_attention=True)
            preds_scaled.append(pred.cpu().numpy())
            time_attn_all.append(attn["time_weights"].cpu().numpy())
            feat_attn_all.append(attn["feature_weights"].cpu().numpy())

    y_pred = scaler_y.inverse_transform(
        np.concatenate(preds_scaled).reshape(-1, 1)
    ).ravel()
    y_true = data["y_test_raw"]
    test_times = pd.to_datetime(data["test_times"])

    metrics = compute_metrics(y_true, y_pred)
    metrics["best_epoch"] = int(checkpoint["epoch"])

    # 24h Persistence baseline: V(t + 24h) = V(t), recovered from last step of speed (col 0)
    v_t_persistence = (
        data["X_test"][:, -1, 0] * scaler_X.scale_[0] + scaler_X.mean_[0]
    )
    persistence_metrics = compute_metrics(y_true, v_t_persistence)

    # Mean attention weights across test samples
    mean_time_attn = np.concatenate(time_attn_all, axis=0).mean(axis=0)  # (96,)
    mean_feat_attn = np.concatenate(feat_attn_all, axis=0).mean(axis=(0, 1))  # (7,)

    summary = {
        "tdam_test": metrics,
        "persistence_24h_baseline": persistence_metrics,
        "mean_feature_attention": {
            name: float(w) for name, w in zip(FEATURE_NAMES, mean_feat_attn)
        },
    }
    (reports_dir / "test_metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    pred_df = pd.DataFrame(
        {
            "timestamp": test_times,
            "observed_speed_kms": y_true,
            "predicted_speed_kms": y_pred,
            "persistence_speed_kms": v_t_persistence,
        }
    )
    pred_df.to_csv(reports_dir / "test_predictions.csv", index=False)

    print("\n=== Test Set Evaluation (Nov–Dec 2017) ===")
    print(f"Best Checkpoint Epoch : {metrics['best_epoch']}")
    print(
        f"TDAM                  -> RMSE: {metrics['rmse_kms']:.2f} km/s | "
        f"MAE: {metrics['mae_kms']:.2f} km/s | r: {metrics['pearson_r']:.4f}"
    )
    print(
        f"24h Persistence       -> RMSE: {persistence_metrics['rmse_kms']:.2f} km/s | "
        f"MAE: {persistence_metrics['mae_kms']:.2f} km/s | r: {persistence_metrics['pearson_r']:.4f}"
    )

    # 1. Time-series forecast plot
    fig, ax = plt.subplots(figsize=(14, 4.5))
    ax.plot(test_times, y_true, label="Observed OMNI2 Speed", color="#1f77b4", linewidth=1.2)
    ax.plot(test_times, y_pred, label="TDAM 24h Forecast", color="#d62728", linewidth=1.2, alpha=0.9)
    ax.set_title(
        f"TDAM 24h Solar Wind Speed Forecast (RMSE = {metrics['rmse_kms']:.2f} km/s, r = {metrics['pearson_r']:.3f})"
    )
    ax.set_ylabel("Bulk Speed (km/s)")
    ax.set_xlabel("UTC Time (2017)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(reports_dir / "test_forecast_timeseries.png", dpi=200)
    plt.close(fig)

    # 2. Mean temporal attention profile across the 96h lookback window
    lag_hours = np.arange(-96, 0)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(lag_hours, mean_time_attn, color="#2ca02c", linewidth=1.8)
    ax.set_title("Mean Temporal Attention Weights Across 96h Lookback Window")
    ax.set_xlabel("Hours Relative to Prediction Issue Time t")
    ax.set_ylabel("Mean Attention Weight")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(reports_dir / "temporal_attention_profile.png", dpi=200)
    plt.close(fig)

    print(f"\nSaved metrics, predictions, and plots to: {reports_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate trained TDAM model on 2017 test split.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    evaluate_model(cfg)