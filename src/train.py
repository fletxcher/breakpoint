import os
import torch
import pandas as pd
import numpy as np
from torch import Tensor
from torch.utils.data import DataLoader, TensorDataset, random_split

from src.architecture import BreakPoint

CONFIG_MAP = {
    "config01": (1.0, 0.20, 200.0, 50.0),
    "config02": (0.2, 0.20, 200.0, 50.0),
    "config03": (0.2, 0.20, 230.0, 50.0),
    "config04": (0.2, 0.12, 200.0, 50.0),
    "config05": (0.2, 0.20, 200.0, 70.0),
}

# Clamp ranges for Gaussian config augmentation
CONFIG_BOUNDS = {
    "infill": (0.0, 1.0),
    "layer_height": (0.08, 0.30),
    "nozzle_temp": (180.0, 260.0),
    "print_speed": (20.0, 100.0),
}

CONFIG_NOISE = [0.01, 0.005, 2.0, 1.0]  # σ per config feature


def load_curves(processed0_dir: str) -> pd.DataFrame:
    rows = []
    for config_name, (infill, lh, temp, speed) in CONFIG_MAP.items():
        config_dir = os.path.join(processed0_dir, config_name)
        for fname in sorted(os.listdir(config_dir)):
            if not fname.endswith(".csv"):
                continue
            fpath = os.path.join(config_dir, fname)
            df = pd.read_csv(fpath, index_col=0)
            df = df[df["stress (mpa)"] >= 0.0].copy()
            df["infill"] = infill
            df["layer_height"] = lh
            df["nozzle_temp"] = temp
            df["print_speed"] = speed
            rows.append(
                df[
                    [
                        "infill",
                        "layer_height",
                        "nozzle_temp",
                        "print_speed",
                        "strain (mm/mm)",
                        "stress (mpa)",
                    ]
                ]
            )
    combined = pd.concat(rows, ignore_index=True)
    combined.columns = [
        "infill",
        "layer_height",
        "nozzle_temp",
        "print_speed",
        "strain",
        "stress",
    ]
    return combined


def build_dataloaders(
    df: pd.DataFrame,
    val_split: float = 0.2,
    batch_size: int = 256,
) -> tuple[DataLoader, DataLoader, Tensor, Tensor]:
    X = torch.tensor(
        df[["infill", "layer_height", "nozzle_temp", "print_speed", "strain"]].values,
        dtype=torch.float32,
    )
    y = torch.tensor(df["stress"].values, dtype=torch.float32)

    input_min = X.min(dim=0).values
    input_max = X.max(dim=0).values

    dataset = TensorDataset(X, y)
    n_val = int(len(dataset) * val_split)
    n_train = len(dataset) - n_val
    train_ds, val_ds = random_split(
        dataset, [n_train, n_val], generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False)
    return train_loader, val_loader, input_min, input_max


def _augment_config(x: Tensor) -> Tensor:
    noise_std = torch.tensor(CONFIG_NOISE + [0.0], dtype=x.dtype, device=x.device)
    x_aug = x + torch.randn_like(x) * noise_std
    bounds_min = torch.tensor(
        [
            CONFIG_BOUNDS["infill"][0],
            CONFIG_BOUNDS["layer_height"][0],
            CONFIG_BOUNDS["nozzle_temp"][0],
            CONFIG_BOUNDS["print_speed"][0],
            0.0,
        ],
        dtype=x.dtype,
        device=x.device,
    )
    bounds_max = torch.tensor(
        [
            CONFIG_BOUNDS["infill"][1],
            CONFIG_BOUNDS["layer_height"][1],
            CONFIG_BOUNDS["nozzle_temp"][1],
            CONFIG_BOUNDS["print_speed"][1],
            1e9,
        ],
        dtype=x.dtype,
        device=x.device,
    )
    return torch.clamp(x_aug, bounds_min, bounds_max)


def _sample_bc_points(x_batch: Tensor) -> Tensor:
    x_bc = x_batch.clone()
    x_bc[:, -1] = 0.0  # set strain to zero
    return x_bc


def train(
    model: BreakPoint,
    train_loader: DataLoader,
    val_loader: DataLoader,
    n_epochs: int = 300,
    lr: float = 1e-3,
    lambda_bc: float = 0.1,
    lambda_mono: float = 0.1,
    lambda_pos: float = 0.1,
    checkpoint_path: str = "models/breakpoint_best.pt",
    normalizer_path: str = "models/normalizer.json",
    device: str = "cpu",
) -> None:
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=20, factor=0.5, min_lr=1e-5
    )
    criterion = torch.nn.MSELoss()
    best_val_loss = float("inf")

    for epoch in range(1, n_epochs + 1):
        model.train()
        total_data_loss = 0.0
        total_phys_loss = 0.0

        for x_batch, y_batch in train_loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            x_aug = _augment_config(x_batch)

            optimizer.zero_grad()
            preds = model(x_aug)
            data_loss = criterion(preds, y_batch)

            x_bc = _sample_bc_points(x_aug)  # already on device, cloned from x_aug
            x_mono = x_aug.clone()
            phys_loss = model.physics_loss(
                x_bc, x_mono, lambda_bc, lambda_mono, lambda_pos
            )

            loss = data_loss + phys_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_data_loss += data_loss.item()
            total_phys_loss += phys_loss.item()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                x_batch, y_batch = x_batch.to(device), y_batch.to(device)
                preds = model(x_batch)
                val_loss += criterion(preds, y_batch).item()

        val_loss /= len(val_loader)
        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model.save(checkpoint_path, normalizer_path)

        if epoch % 25 == 0 or epoch == 1:
            n = len(train_loader)
            print(
                f"Epoch {epoch:4d}/{n_epochs} | "
                f"data={total_data_loss/n:.4f} | "
                f"phys={total_phys_loss/n:.4f} | "
                f"val={val_loss:.4f} | "
                f"best_val={best_val_loss:.4f}"
            )

    print(f"\nTraining complete. Best val MSE: {best_val_loss:.4f} MPa²")


if __name__ == "__main__":
    processed0_dir = "processed0"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    df = load_curves(processed0_dir)
    print(
        f"Loaded {len(df):,} data points across "
        f"{df.groupby(['infill','layer_height','nozzle_temp','print_speed']).ngroups} configs"
    )
    print(
        df.groupby(["infill", "layer_height", "nozzle_temp", "print_speed"])
        .size()
        .rename("rows")
    )

    train_loader, val_loader, input_min, input_max = build_dataloaders(df)

    model = BreakPoint()
    model.set_normalizer(input_min, input_max)

    train(
        model,
        train_loader,
        val_loader,
        n_epochs=300,
        lr=1e-3,
        device=device,
    )
