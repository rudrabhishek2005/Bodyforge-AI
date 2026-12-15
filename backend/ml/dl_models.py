"""PyTorch Sequence Models: Base Paper 1D-CNN, BiLSTM, and Improved CNN-BiLSTM-Attention."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class BasePaperCNN1D(nn.Module):
    """Exact 1D-CNN + Global Average Pooling from Woo & Jeong (IEEE Access, 2025)."""

    def __init__(self, in_channels: int, num_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, 128, kernel_size=9, padding=4),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Conv1d(128, 256, kernel_size=6, padding=3),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Conv1d(256, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.5),
        )
        self.head = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C) -> (B, C, T)
        z = self.net(x.transpose(1, 2))
        gap = z.mean(dim=-1)
        return self.head(gap)


class BiLSTMClassifier(nn.Module):
    """2-Layer Bidirectional LSTM with Mean+Max temporal pooling."""

    def __init__(self, in_channels: int, num_classes: int, hidden: int = 64) -> None:
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_channels, 64), nn.LayerNorm(64), nn.GELU())
        self.lstm = nn.LSTM(64, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=0.3)
        self.head = nn.Sequential(
            nn.Dropout(0.35),
            nn.Linear(hidden * 4, 64),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.lstm(self.proj(x))
        pooled = torch.cat([h.mean(dim=1), h.max(dim=1).values], dim=-1)
        return self.head(pooled)


class ImprovedCNNBiLSTMAttn(nn.Module):
    """Proposed Body Forge Architecture: Multi-Scale Conv1D + BiGRU + Temporal Attention Pooling."""

    def __init__(self, in_channels: int, num_classes: int) -> None:
        super().__init__()
        self.branch3 = nn.Conv1d(in_channels, 48, kernel_size=3, padding=1)
        self.branch7 = nn.Conv1d(in_channels, 48, kernel_size=7, padding=3)
        self.stem_norm = nn.Sequential(nn.BatchNorm1d(96), nn.GELU(), nn.Dropout(0.25))

        self.conv_res = nn.Sequential(
            nn.Conv1d(96, 96, kernel_size=5, padding=2),
            nn.BatchNorm1d(96),
            nn.GELU(),
            nn.Dropout(0.3),
        )
        self.rnn = nn.GRU(96, 64, num_layers=2, batch_first=True, bidirectional=True, dropout=0.3)
        self.attn = nn.Sequential(nn.Linear(128, 64), nn.Tanh(), nn.Linear(64, 1))
        self.head = nn.Sequential(
            nn.LayerNorm(256),
            nn.Dropout(0.35),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xt = x.transpose(1, 2)
        stem = self.stem_norm(torch.cat([self.branch3(xt), self.branch7(xt)], dim=1))
        feat = (stem + self.conv_res(stem)).transpose(1, 2)
        seq_out, _ = self.rnn(feat)
        w = torch.softmax(self.attn(seq_out), dim=1)
        attn_pool = (seq_out * w).sum(dim=1)
        mean_pool = seq_out.mean(dim=1)
        return self.head(torch.cat([attn_pool, mean_pool], dim=-1))


def augment_training_sequences(
    X: np.ndarray, y: np.ndarray, multiplier: int = 4, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Physiological time-warping + small jitter augmentation applied STRICTLY to training split."""
    rng = np.random.default_rng(seed)
    n, t_len, c = X.shape
    Xs, ys = [X.copy()], [y.copy()]
    base_grid = np.linspace(0.0, 1.0, t_len)
    for _ in range(multiplier):
        aug = np.empty_like(X)
        for i in range(n):
            speed = rng.uniform(0.88, 1.12)
            shift = rng.uniform(-0.04, 0.04)
            src = np.clip(base_grid * speed + shift, 0.0, 1.0)
            for ch in range(c):
                aug[i, :, ch] = np.interp(src, base_grid, X[i, :, ch])
            aug[i] += rng.normal(0.0, 0.015, size=(t_len, c)).astype(np.float32)
        Xs.append(aug)
        ys.append(y.copy())
    return np.concatenate(Xs, axis=0), np.concatenate(ys, axis=0)


def train_torch_classifier(
    model_cls,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    num_classes: int,
    checkpoint_path: Path,
    epochs: int = 60,
    batch_size: int = 32,
    lr: float = 1e-3,
    seed: int = 42,
) -> dict[str, Any]:
    """Train PyTorch sequence model with training-only scaling/aug, ReduceLROnPlateau, EarlyStopping & Checkpointing."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Fit channel-wise mean/std strictly on training set
    mean = X_train.mean(axis=(0, 1), keepdims=True)
    std = np.where(X_train.std(axis=(0, 1), keepdims=True) < 1e-5, 1.0, X_train.std(axis=(0, 1), keepdims=True))
    X_tr_n = ((X_train - mean) / std).astype(np.float32)
    X_va_n = ((X_val - mean) / std).astype(np.float32)

    X_aug, y_aug = augment_training_sequences(X_tr_n, y_train, multiplier=4, seed=seed)

    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_aug), torch.from_numpy(y_aug).long()),
        batch_size=min(batch_size, len(X_aug)),
        shuffle=True,
    )

    model = model_cls(X_train.shape[-1], num_classes).to(device)
    counts = np.bincount(y_train, minlength=num_classes).astype(np.float32)
    weights = torch.tensor(counts.sum() / np.maximum(counts, 1.0), dtype=torch.float32, device=device)
    weights = weights / weights.mean()
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    history = []

    X_va_t = torch.from_numpy(X_va_n).to(device)
    y_va_t = torch.from_numpy(y_val).long().to(device)

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss_sum, tr_correct, tr_tot = 0.0, 0, 0
        for bx, by in tr_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tr_loss_sum += float(loss.item()) * len(by)
            tr_correct += int((logits.argmax(dim=1) == by).sum().item())
            tr_tot += len(by)

        model.eval()
        with torch.no_grad():
            va_logits = model(X_va_t)
            va_loss = float(criterion(va_logits, y_va_t).item())
            va_acc = float((va_logits.argmax(dim=1) == y_va_t).float().mean().item())

        tr_loss = tr_loss_sum / max(tr_tot, 1)
        tr_acc = tr_correct / max(tr_tot, 1)
        scheduler.step(va_loss)
        history.append({"epoch": epoch, "train_loss": round(tr_loss, 4), "val_loss": round(va_loss, 4), "train_acc": round(tr_acc, 4), "val_acc": round(va_acc, 4)})

        if va_loss < best_val_loss - 1e-4:
            best_val_loss = va_loss
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= 14:
                break

    model.load_state_dict(best_state)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "mean": mean,
            "std": std,
            "in_channels": X_train.shape[-1],
            "num_classes": num_classes,
            "model_name": model_cls.__name__,
        },
        checkpoint_path,
    )
    return {"model": model, "mean": mean, "std": std, "history": history, "device": device}


def predict_torch_proba(bundle: dict[str, Any], X: np.ndarray) -> np.ndarray:
    model = bundle["model"]
    device = bundle["device"]
    X_n = ((X - bundle["mean"]) / bundle["std"]).astype(np.float32)
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(X_n).to(device))
        return torch.softmax(logits, dim=-1).cpu().numpy()
