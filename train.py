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


def train_one_fold(
    batteries,
    train_names,
    val_names,
    seq_len=16,
    batch_size=32,
    epochs=150,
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

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {
                "model_state_dict": model.state_dict(),
                "mean": train_ds.mean,
                "std": train_ds.std,
                "input_dim": input_dim,
                "seq_len": seq_len,
            }

    return best_state, history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--save_dir", type=str, default="checkpoints")
    parser.add_argument("--seq_len", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--inspect_only", action="store_true")
    args = parser.parse_args()

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.inspect_only:
        import glob
        for f in sorted(glob.glob(os.path.join(args.data_dir, "*.mat"))):
            inspect_mat_file(f)
        return

    os.makedirs(args.save_dir, exist_ok=True)
    batteries = load_all_batteries(args.data_dir)
    names = list(batteries.keys())
    print(f"Loaded {len(names)} batteries: {names}")

    all_histories = {}
    for test_battery in names:
        train_batteries = [b for b in names if b != test_battery]
        print(f"Training Leave-One-Out fold | Test Battery: {test_battery}")
        best_state, history = train_one_fold(
            batteries=batteries,
            train_names=train_batteries,
            val_names=[test_battery],
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            epochs=args.epochs,
            lr=args.lr,
            device=device,
        )
        ckpt_path = os.path.join(args.save_dir, f"model_test_{test_battery}.pt")
        torch.save(best_state, ckpt_path)
        all_histories[test_battery] = history

    with open(os.path.join(args.save_dir, "training_history.json"), "w") as f:
        json.dump(all_histories, f, indent=2)
    print(f"Training complete. Checkpoints saved to {args.save_dir}/")


if __name__ == "__main__":
    main()
