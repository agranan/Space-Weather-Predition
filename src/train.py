from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, TensorDataset

from src.models.tdam import TDAM


def load_config(config_path: str | Path = "configs/config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_model(cfg: dict) -> None:
    paths = cfg["paths"]
    prep_cfg = cfg["preprocessing"]
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]

    seed = int(train_cfg.get("seed", 42))
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training TDAM on device: {device}")

    processed_dir = Path(paths["processed_dir"])
    ckpt_dir = Path(paths.get("checkpoints_dir", "checkpoints"))
    reports_dir = Path(paths.get("reports_dir", "reports"))
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    data = np.load(processed_dir / "tdam_2017_splits.npz")
    scalers = joblib.load(processed_dir / "scalers.joblib")
    scaler_y = scalers["scaler_y"]

    train_ds = TensorDataset(
        torch.from_numpy(data["X_train"]),
        torch.from_numpy(data["y_train"]),
    )
    val_ds = TensorDataset(
        torch.from_numpy(data["X_val"]),
        torch.from_numpy(data["y_val"]),
    )

    batch_size = int(train_cfg.get("batch_size", 64))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = TDAM(
        input_features=int(model_cfg.get("input_features", 7)),
        latent_channels=int(model_cfg.get("latent_channels", 3)),
        gru_hidden_size=int(model_cfg.get("gru_hidden_size", 32)),
        seq_len=int(prep_cfg.get("sequence_length", 96)),
        dropout=float(model_cfg.get("dropout", 0.1)),
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(train_cfg.get("learning_rate", 1e-3)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-5)),
    )
    criterion = nn.MSELoss()

    epochs = int(train_cfg.get("epochs", 100))
    patience = int(train_cfg.get("patience", 15))
    best_val_loss = float("inf")
    epochs_no_improve = 0
    history = []

    y_val_raw = data["y_val_raw"]

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            optimizer.step()
            train_loss_sum += loss.item() * len(xb)

        train_mse = train_loss_sum / len(train_ds)

        model.eval()
        val_loss_sum = 0.0
        val_preds_scaled = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                preds = model(xb)
                loss = criterion(preds, yb)
                val_loss_sum += loss.item() * len(xb)
                val_preds_scaled.append(preds.cpu().numpy())

        val_mse = val_loss_sum / len(val_ds)
        val_preds_kms = scaler_y.inverse_transform(
            np.concatenate(val_preds_scaled).reshape(-1, 1)
        ).ravel()
        val_rmse_kms = float(np.sqrt(np.mean((val_preds_kms - y_val_raw) ** 2)))

        history.append(
            {
                "epoch": epoch,
                "train_mse": train_mse,
                "val_mse": val_mse,
                "val_rmse_kms": val_rmse_kms,
            }
        )

        if val_mse < best_val_loss:
            best_val_loss = val_mse
            epochs_no_improve = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_mse": val_mse,
                    "val_rmse_kms": val_rmse_kms,
                    "model_config": model_cfg,
                },
                ckpt_dir / "tdam_best.pt",
            )
            marker = " *"
        else:
            epochs_no_improve += 1
            marker = ""

        if epoch == 1 or epoch % 5 == 0 or marker:
            print(
                f"Epoch {epoch:03d}/{epochs:03d} | "
                f"Train MSE: {train_mse:.4f} | "
                f"Val MSE: {val_mse:.4f} | "
                f"Val RMSE: {val_rmse_kms:.2f} km/s{marker}"
            )

        if epochs_no_improve >= patience:
            print(f"Early stopping triggered at epoch {epoch}.")
            break

    (reports_dir / "train_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    print(f"Best checkpoint saved to: {ckpt_dir / 'tdam_best.pt'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train TDAM model on 2017 dataset.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    train_model(cfg)