#!/usr/bin/env python3
"""
train_gesture_model.py

Train a small neural network on 6x7 photodiode gesture frames saved as .npz
files by heatmap_host.py, then export a TorchScript model that inference_host.py
can load directly.

Expected default files in the current directory:
    nonegesture.npz
    peacegesture.npz
    cgesture.npz
    tgesture.npz

Each .npz should contain:
    frames: shape (M, 6, 7) or (M, 42)
    labels: optional, not required when using the default per-file labels

Class order is intentionally fixed to match inference_host.py:
    ["none", "peace", "C", "T"]

Example:
    python train_gesture_model.py
    python train_gesture_model.py --epochs 400 --model-out gesture_net.pt
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROWS = 6
COLS = 7
NUM_PIXELS = ROWS * COLS
ADC_MAX = 1023.0
CLASS_NAMES = ["none", "peace", "C", "T"]
LABEL_TO_INDEX = {name: i for i, name in enumerate(CLASS_NAMES)}


class GestureNet(nn.Module):
    """Small MLP for 6x7 frames. Input: (N,1,6,7). Output: 4 logits."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(NUM_PIXELS, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, len(CLASS_NAMES)),
        )

    def forward(self, x):
        return self.net(x)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def normalize_frames(frames: np.ndarray) -> np.ndarray:
    frames = np.asarray(frames, dtype=np.float32)

    if frames.ndim == 2 and frames.shape[1] == NUM_PIXELS:
        frames = frames.reshape(-1, ROWS, COLS)

    if frames.ndim != 3 or frames.shape[1:] != (ROWS, COLS):
        raise ValueError(
            f"Expected frames shaped (M,{ROWS},{COLS}) or (M,{NUM_PIXELS}); "
            f"got {frames.shape}."
        )

    # heatmap_host.py saves normalized frames, but allow raw ADC frames too.
    if np.nanmax(frames) > 1.5:
        frames = frames / ADC_MAX

    frames = np.clip(frames, 0.0, 1.0)
    return frames.astype(np.float32)


def load_one_npz(path: Path, label: str) -> tuple[np.ndarray, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(f"Could not find {path}")

    data = np.load(path, allow_pickle=True)
    if "frames" not in data:
        raise KeyError(f"{path} does not contain a 'frames' array")

    frames = normalize_frames(data["frames"])
    labels = np.full((len(frames),), LABEL_TO_INDEX[label], dtype=np.int64)
    return frames, labels


def load_dataset(args) -> tuple[np.ndarray, np.ndarray]:
    files = [
        (args.none, "none"),
        (args.peace, "peace"),
        (args.c, "C"),
        (args.t, "T"),
    ]

    xs, ys = [], []
    for paths, label in files:
        for path in paths:
            frames, labels = load_one_npz(Path(path), label)
            xs.append(frames)
            ys.append(labels)
            print(f"Loaded {path}: {len(frames)} frames -> {label}")

    X = np.concatenate(xs, axis=0)
    y = np.concatenate(ys, axis=0)
    return X, y


def train_test_split(X: np.ndarray, y: np.ndarray, test_split: float, seed: int):
    rng = np.random.default_rng(seed)
    train_idx, test_idx = [], []

    # Stratified split so each gesture appears in train and test when possible.
    for cls in range(len(CLASS_NAMES)):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        n_test = max(1, int(round(len(idx) * test_split))) if len(idx) > 1 else 0
        test_idx.extend(idx[:n_test])
        train_idx.extend(idx[n_test:])

    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return X[train_idx], y[train_idx], X[test_idx], y[test_idx]


def augment_batch(x: torch.Tensor) -> torch.Tensor:
    """Simple brightness/noise robustness. Only used during training."""
    # x shape: (B,1,6,7), values in [0,1]
    scale = torch.empty((x.shape[0], 1, 1, 1), device=x.device).uniform_(0.80, 1.20)
    offset = torch.empty((x.shape[0], 1, 1, 1), device=x.device).uniform_(-0.05, 0.05)
    noise = torch.randn_like(x) * 0.02
    return torch.clamp(x * scale + offset + noise, 0.0, 1.0)


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    total = 0
    correct = 0
    loss_sum = 0.0
    criterion = nn.CrossEntropyLoss()
    cm = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=int)

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            pred = torch.argmax(logits, dim=1)

            total += yb.numel()
            correct += int((pred == yb).sum().item())
            loss_sum += float(loss.item()) * yb.numel()
            for a, p in zip(yb.cpu().numpy(), pred.cpu().numpy()):
                cm[int(a), int(p)] += 1

    return loss_sum / max(total, 1), correct / max(total, 1), cm


def print_confusion_matrix(cm: np.ndarray) -> None:
    print("\nConfusion matrix: rows=actual, cols=predicted")
    header = "         " + "  ".join(f"{c:^7s}" for c in CLASS_NAMES)
    print(header)
    for i, row in enumerate(cm):
        print(f"{CLASS_NAMES[i]:>7s}  " + "  ".join(f"{v:^7d}" for v in row))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--none", nargs="+", default=["nonegesture.npz"], help="NPZ file(s) for none class")
    parser.add_argument("--peace", nargs="+", default=["peacegesture.npz"], help="NPZ file(s) for peace class")
    parser.add_argument("--c", nargs="+", default=["cgesture.npz"], help="NPZ file(s) for C class")
    parser.add_argument("--t", nargs="+", default=["tgesture.npz"], help="NPZ file(s) for T class")
    parser.add_argument("--model-out", default="gesture_net.pt", help="TorchScript model output")
    parser.add_argument("--weights-out", default="gesture_net_state_dict.pth", help="PyTorch state_dict output")
    parser.add_argument("--history-out", default="training_history.json")
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--test-split", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-augment", action="store_true", help="disable brightness/noise augmentation")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Class order: {CLASS_NAMES}")

    X, y = load_dataset(args)
    print(f"Total frames: {len(X)}")
    for i, name in enumerate(CLASS_NAMES):
        print(f"  {name:>5s}: {(y == i).sum()} frames")

    X_train, y_train, X_test, y_test = train_test_split(X, y, args.test_split, args.seed)
    print(f"Train frames: {len(X_train)}")
    print(f"Test frames:  {len(X_test)}")

    # Add channel dimension for inference_host compatibility: (N,1,6,7)
    X_train_t = torch.from_numpy(X_train[:, None, :, :]).float()
    y_train_t = torch.from_numpy(y_train).long()
    X_test_t = torch.from_numpy(X_test[:, None, :, :]).float()
    y_test_t = torch.from_numpy(y_test).long()

    train_loader = DataLoader(
        TensorDataset(X_train_t, y_train_t),
        batch_size=args.batch_size,
        shuffle=True,
    )
    test_loader = DataLoader(
        TensorDataset(X_test_t, y_test_t),
        batch_size=args.batch_size,
        shuffle=False,
    )

    model = GestureNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            if not args.no_augment:
                xb = augment_batch(xb)

            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item()) * yb.numel()
            seen += yb.numel()

        if epoch == 1 or epoch % 25 == 0 or epoch == args.epochs:
            train_loss, train_acc, _ = evaluate(model, train_loader, device)
            test_loss, test_acc, _ = evaluate(model, test_loader, device)
            entry = {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "test_loss": test_loss,
                "test_acc": test_acc,
            }
            history.append(entry)
            print(
                f"Epoch {epoch:4d} | "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.3f} | "
                f"test_loss={test_loss:.4f} test_acc={test_acc:.3f}"
            )

    test_loss, test_acc, cm = evaluate(model, test_loader, device)
    print(f"\nFinal test accuracy: {test_acc:.3f}")
    print_confusion_matrix(cm)

    model.eval()
    scripted = torch.jit.script(model.cpu())
    scripted.save(args.model_out)
    torch.save(model.state_dict(), args.weights_out)

    with open(args.history_out, "w", encoding="utf-8") as f:
        json.dump(
            {
                "class_names": CLASS_NAMES,
                "rows": ROWS,
                "cols": COLS,
                "model_out": args.model_out,
                "weights_out": args.weights_out,
                "history": history,
                "final_test_acc": test_acc,
                "confusion_matrix": cm.tolist(),
                "augmentation": not args.no_augment,
            },
            f,
            indent=2,
        )

    print(f"\nSaved TorchScript model: {args.model_out}")
    print(f"Saved state_dict weights: {args.weights_out}")
    print(f"Saved training history: {args.history_out}")
    print("\nRun inference with:")
    print(f"  python inference_host.py --port YOUR_PORT --model {args.model_out} --show")


if __name__ == "__main__":
    main()
