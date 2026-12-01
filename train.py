import argparse
import json
import os
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import BatteryRULDataset, inspect_mat_file, load_all_batteries
from model import CNNBiLSTMAttention


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_folds(names, max_folds=5):
    if len(names) <= max_folds:
        return [[b] for b in names]
    folds = [[] for _ in range(max_folds)]
    for idx, b in enumerate(names):
        folds[idx % max_folds].append(b)
    return folds


def train_one_fold(
    batteries,
    train_names,
    val_names,
    seq_len=16,
    batch_size=64,
    epochs=100,
    lr=1e-3,
    device="cpu",
):
    train_ds = BatteryRULDataset(batteries, train_names, seq_len=seq_len)
    val_ds = BatteryRULDataset(
        batteries, val_names, seq_len=seq_len, mean=train_ds.mean, std=train_ds.std
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    input_dim = train_ds.X.shape[-1]
    model = CNNBiLSTMAttention(input_dim=input_dim).to(device)

    criterion = nn.HuberLoss(delta=5.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_loss = float("inf")
    best_state = None
    history = {"train_loss": [], "val_loss": []}

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for X_b, y_b in train_loader:
            X_b, y_b = X_b.to(device), y_b.to(device)
            optimizer.zero_grad()
            preds, _ = model(X_b)
            loss = criterion(preds, y_b)
            if torch.isnan(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item() * len(X_b)
        train_loss /= len(train_ds)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X_b, y_b in val_loader:
                X_b, y_b = X_b.to(device), y_b.to(device)
                preds, _ = model(X_b)
                loss = criterion(preds, y_b)
                val_loss += loss.item() * len(X_b)
        val_loss /= len(val_ds)

        scheduler.step()
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if np.isfinite(val_loss) and (val_loss <= best_val_loss or best_state is None):
            best_val_loss = val_loss
            best_state = {
                "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "mean": train_ds.mean,
                "std": train_ds.std,
                "input_dim": input_dim,
                "seq_len": seq_len,
                "val_batteries": val_names,
            }

    return best_state, history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--save_dir", type=str, default="checkpoints")
    parser.add_argument("--seq_len", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max_folds", type=int, default=5)
    parser.add_argument("--inspect_only", action="store_true")
    args = parser.parse_args()

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    if args.inspect_only:
        import glob
        for f in sorted(glob.glob(os.path.join(args.data_dir, "*.mat"))):
            inspect_mat_file(f)
        return

    os.makedirs(args.save_dir, exist_ok=True)
    batteries = load_all_batteries(args.data_dir, min_cycles=args.seq_len)
    names = list(batteries.keys())
    print(f"Loaded {len(names)} valid batteries: {names}")

    folds = build_folds(names, max_folds=args.max_folds)
    all_histories = {}
    fold_map = {}

    for fold_idx, val_batteries in enumerate(folds):
        train_batteries = [b for b in names if b not in val_batteries]
        print(f"Training Fold {fold_idx + 1}/{len(folds)} | Held-out Test Batteries: {val_batteries}")
        best_state, history = train_one_fold(
            batteries=batteries,
            train_names=train_batteries,
            val_names=val_batteries,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            epochs=args.epochs,
            lr=args.lr,
            device=device,
        )
        ckpt_name = f"model_fold_{fold_idx}.pt"
        torch.save(best_state, os.path.join(args.save_dir, ckpt_name))
        all_histories[f"fold_{fold_idx}"] = history
        fold_map[f"fold_{fold_idx}"] = {
            "checkpoint": ckpt_name,
            "test_batteries": val_batteries,
        }

    with open(os.path.join(args.save_dir, "folds.json"), "w") as f:
        json.dump(fold_map, f, indent=2)

    with open(os.path.join(args.save_dir, "training_history.json"), "w") as f:
        json.dump(all_histories, f, indent=2)

    print(f"Training complete. Checkpoints saved to {args.save_dir}/")


if __name__ == "__main__":
    main()
