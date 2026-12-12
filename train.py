import argparse
import json
import os
import random
import numpy as np
import torch
import torch.nn as nn

from dataset import BatteryRULDataset, FEATURE_SETS, inspect_mat_file, load_all_batteries
from model import build_model


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_inner_split(
    batteries,
    train_names,
    val_names,
    model_name="cnn_bilstm_attn",
    feature_indices=None,
    seq_len=16,
    batch_size=64,
    epochs=100,
    lr=2e-3,
    weight_decay=1e-3,
    device="cpu",
):
    train_ds = BatteryRULDataset(
        batteries, train_names, seq_len=seq_len, feature_indices=feature_indices
    )
    val_ds = BatteryRULDataset(
        batteries,
        val_names,
        seq_len=seq_len,
        feature_indices=feature_indices,
        mean=train_ds.mean,
        std=train_ds.std,
    )

    X_tr = train_ds.X.to(device)
    y_tr = train_ds.y.to(device)
    X_va = val_ds.X.to(device)
    y_va = val_ds.y.to(device)

    input_dim = X_tr.shape[-1]
    model = build_model(model_name, input_dim=input_dim, seq_len=seq_len).to(device)

    criterion = nn.HuberLoss(delta=5.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_loss = float("inf")
    best_weights = None
    history = {"train_loss": [], "val_loss": [], "train_rmse": [], "val_rmse": []}
    n_tr = len(X_tr)

    for _ in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        train_loss_t = torch.zeros((), device=device)
        train_sq_t = torch.zeros((), device=device)
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            X_b = X_tr[idx]
            y_b = y_tr[idx]
            optimizer.zero_grad(set_to_none=True)
            preds, _ = model(X_b)
            loss = criterion(preds, y_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss_t += loss.detach() * len(X_b)
            train_sq_t += torch.sum((preds.detach() - y_b) ** 2)
        train_loss = float(train_loss_t.item()) / n_tr
        train_rmse = float(np.sqrt(float(train_sq_t.item()) / n_tr))

        model.eval()
        with torch.no_grad():
            val_preds, _ = model(X_va)
            val_loss = float(criterion(val_preds, y_va).item())
            val_rmse = float(torch.sqrt(torch.mean((val_preds - y_va) ** 2)).item())

        scheduler.step()
        history["train_loss"].append(round(train_loss, 4))
        history["val_loss"].append(round(val_loss, 4))
        history["train_rmse"].append(round(train_rmse, 4))
        history["val_rmse"].append(round(val_rmse, 4))

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    return {
        "model_state_dict": best_weights,
        "mean": train_ds.mean,
        "std": train_ds.std,
        "input_dim": input_dim,
        "seq_len": seq_len,
        "val_battery": val_names[0],
        "best_val_loss": float(best_val_loss),
    }, history


def train_nested_lobo_fold(
    batteries,
    names,
    test_battery,
    model_name="cnn_bilstm_attn",
    feature_set="full",
    seq_len=16,
    batch_size=64,
    epochs=100,
    lr=2e-3,
    weight_decay=1e-3,
    device="cpu",
):
    feat_idx = FEATURE_SETS[feature_set]
    others = [b for b in names if b != test_battery]
    inner_models = []
    inner_histories = []

    for val_battery in others:
        train_batteries = [b for b in others if b != val_battery]
        state, hist = train_inner_split(
            batteries=batteries,
            train_names=train_batteries,
            val_names=[val_battery],
            model_name=model_name,
            feature_indices=feat_idx,
            seq_len=seq_len,
            batch_size=batch_size,
            epochs=epochs,
            lr=lr,
            weight_decay=weight_decay,
            device=device,
        )
        inner_models.append(state)
        inner_histories.append(hist)

    avg_train_rmse = np.mean([h["train_rmse"] for h in inner_histories], axis=0).tolist()
    avg_val_rmse = np.mean([h["val_rmse"] for h in inner_histories], axis=0).tolist()
    fold_bundle = {
        "model_name": model_name,
        "feature_set": feature_set,
        "feature_indices": feat_idx,
        "seq_len": seq_len,
        "test_battery": test_battery,
        "inner_models": inner_models,
    }
    return fold_bundle, {"train_rmse": avg_train_rmse, "val_rmse": avg_val_rmse}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--save_dir", type=str, default="checkpoints")
    parser.add_argument("--model_name", type=str, default="cnn_bilstm_attn")
    parser.add_argument("--feature_set", type=str, default="full")
    parser.add_argument("--seq_len", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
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
    print(f"Loaded {len(names)} curated batteries: {names} | device={device}")

    all_histories = {}
    for test_battery in names:
        print(f"Nested LOBO fold | Model: {args.model_name} | Features: {args.feature_set} | Test: {test_battery}")
        fold_bundle, hist = train_nested_lobo_fold(
            batteries=batteries,
            names=names,
            test_battery=test_battery,
            model_name=args.model_name,
            feature_set=args.feature_set,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            device=device,
        )
        ckpt_path = os.path.join(args.save_dir, f"model_test_{test_battery}.pt")
        torch.save(fold_bundle, ckpt_path)
        all_histories[test_battery] = hist

    with open(os.path.join(args.save_dir, "training_history.json"), "w") as f:
        json.dump(all_histories, f, indent=2)
    print(f"Training complete. Checkpoints saved to {args.save_dir}/")


if __name__ == "__main__":
    main()
