import argparse
import json
import os
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from dataset import BatteryRULDataset, load_all_batteries
from model import CNNBiLSTMAttention


def evaluate_all(data_dir="data", ckpt_dir="checkpoints", results_dir="results"):
    os.makedirs(results_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batteries = load_all_batteries(data_dir)

    summary_metrics = {}
    num_bats = len(batteries)
    fig, axes = plt.subplots(num_bats, 1, figsize=(10, 3.5 * num_bats), squeeze=False)

    for idx, (test_battery, _) in enumerate(batteries.items()):
        ckpt_path = os.path.join(ckpt_dir, f"model_test_{test_battery}.pt")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

        ds = BatteryRULDataset(
            batteries,
            [test_battery],
            seq_len=ckpt["seq_len"],
            mean=ckpt["mean"],
            std=ckpt["std"],
        )

        model = CNNBiLSTMAttention(input_dim=ckpt["input_dim"]).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        with torch.no_grad():
            preds, attn = model(ds.X.to(device))
            y_pred = preds.cpu().numpy().flatten()
            y_true = ds.y.numpy().flatten()

        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        mae = float(mean_absolute_error(y_true, y_pred))
        r2 = float(r2_score(y_true, y_pred))

        summary_metrics[test_battery] = {
            "RMSE_cycles": round(rmse, 3),
            "MAE_cycles": round(mae, 3),
            "R2": round(r2, 4),
        }

        cycles = np.arange(ckpt["seq_len"], ckpt["seq_len"] + len(y_true))
        ax = axes[idx, 0]
        ax.plot(cycles, y_true, label="Actual RUL", linewidth=2, color="#1f77b4")
        ax.plot(cycles, y_pred, label="Predicted RUL", linewidth=2, linestyle="--", color="#d62728")
        ax.fill_between(cycles, y_true, y_pred, alpha=0.15, color="#d62728")
        ax.set_title(f"Battery {test_battery} | RMSE: {rmse:.2f} cycles | MAE: {mae:.2f} cycles | R2: {r2:.3f}")
        ax.set_xlabel("Cycle Number")
        ax.set_ylabel("Remaining Useful Life (Cycles)")
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(results_dir, "rul_predictions.png")
    plt.savefig(plot_path, dpi=200)
    plt.close()

    with open(os.path.join(results_dir, "metrics.json"), "w") as f:
        json.dump(summary_metrics, f, indent=2)

    print("Evaluation Results:")
    for bat, m in summary_metrics.items():
        print(f"  {bat}: RMSE={m['RMSE_cycles']} | MAE={m['MAE_cycles']} | R2={m['R2']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--ckpt_dir", type=str, default="checkpoints")
    parser.add_argument("--results_dir", type=str, default="results")
    args = parser.parse_args()
    evaluate_all(args.data_dir, args.ckpt_dir, args.results_dir)
