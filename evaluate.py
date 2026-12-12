import argparse
import json
import os
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

from dataset import (
    BatteryRULDataset,
    FEATURE_SETS,
    audit_dataset,
    load_all_batteries,
)
from model import build_model
from train import set_seed, train_nested_lobo_fold


def predict_fold_bundle(bundle, batteries, test_battery, device):
    preds_list = []
    attn_list = []
    feat_idx = bundle["feature_indices"]
    seq_len = bundle["seq_len"]
    model_name = bundle["model_name"]

    for inner in bundle["inner_models"]:
        ds = BatteryRULDataset(
            batteries,
            [test_battery],
            seq_len=seq_len,
            feature_indices=feat_idx,
            mean=inner["mean"],
            std=inner["std"],
        )
        model = build_model(model_name, input_dim=inner["input_dim"], seq_len=seq_len).to(device)
        model.load_state_dict(inner["model_state_dict"])
        model.eval()
        with torch.no_grad():
            preds, attn = model(ds.X.to(device))
            preds_list.append(preds.cpu().numpy().flatten())
            if attn is not None:
                attn_list.append(attn.squeeze(-1).cpu().numpy())

    y_pred = np.clip(np.mean(preds_list, axis=0), 0.0, None)
    y_true = ds.y.numpy().flatten()
    mean_attn = np.mean(attn_list, axis=0) if attn_list else None
    return y_true, y_pred, ds.cap, ds.cap_diff, mean_attn


def compute_metrics(y_true, y_pred):
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    bias = float(np.mean(y_pred - y_true))
    return {
        "RMSE": round(rmse, 3),
        "MAE": round(mae, 3),
        "R2": round(r2, 4),
        "Bias": round(bias, 3),
    }


def eval_physics_baseline(batteries, names, seq_len=16):
    per_cell = {}
    all_true = []
    all_pred = []
    for tb in names:
        feats = batteries[tb]["features"]
        rul = batteries[tb]["rul"]
        y_true = rul[seq_len - 1 :]
        margin = feats[seq_len - 1 :, 0]
        rate = np.clip(feats[seq_len - 1 :, 3], 0.002, 0.025)
        y_pred = np.clip(margin / rate, 0.0, 220.0)
        per_cell[tb] = compute_metrics(y_true, y_pred)
        all_true.append(y_true)
        all_pred.append(y_pred)
    y_t = np.concatenate(all_true)
    y_p = np.concatenate(all_pred)
    overall = compute_metrics(y_t, y_p)
    overall["mean_cell_RMSE"] = round(float(np.mean([v["RMSE"] for v in per_cell.values()])), 3)
    overall["mean_cell_MAE"] = round(float(np.mean([v["MAE"] for v in per_cell.values()])), 3)
    overall["mean_cell_R2"] = round(float(np.mean([v["R2"] for v in per_cell.values()])), 4)
    return overall, per_cell


def eval_ridge(batteries, names, feature_set="full", alpha=10.0, seq_len=16):
    feat_idx = FEATURE_SETS[feature_set]
    per_cell = {}
    preds_by_cell = {}
    all_true = []
    all_pred = []
    for tb in names:
        tr_X = np.vstack([batteries[b]["features"][seq_len - 1 :, feat_idx] for b in names if b != tb])
        tr_y = np.concatenate([batteries[b]["rul"][seq_len - 1 :] for b in names if b != tb])
        te_X = batteries[tb]["features"][seq_len - 1 :, feat_idx]
        te_y = batteries[tb]["rul"][seq_len - 1 :]

        scaler = StandardScaler().fit(tr_X)
        reg = Ridge(alpha=alpha).fit(scaler.transform(tr_X), tr_y)
        y_pred = np.clip(reg.predict(scaler.transform(te_X)), 0.0, None)

        per_cell[tb] = compute_metrics(te_y, y_pred)
        preds_by_cell[tb] = (te_y, y_pred)
        all_true.append(te_y)
        all_pred.append(y_pred)

    y_t = np.concatenate(all_true)
    y_p = np.concatenate(all_pred)
    overall = compute_metrics(y_t, y_p)
    overall["mean_cell_RMSE"] = round(float(np.mean([v["RMSE"] for v in per_cell.values()])), 3)
    overall["mean_cell_MAE"] = round(float(np.mean([v["MAE"] for v in per_cell.values()])), 3)
    overall["mean_cell_R2"] = round(float(np.mean([v["R2"] for v in per_cell.values()])), 4)
    return overall, per_cell, preds_by_cell


def eval_ridge_alpha_sweep(batteries, names, seq_len=16):
    feat_idx = FEATURE_SETS["full"]
    alphas = [0.01, 0.1, 1.0, 10.0, 50.0, 100.0, 500.0, 1000.0]
    sweep = []
    for alpha in alphas:
        tr_rmses = []
        va_rmses = []
        for tb in names:
            others = [b for b in names if b != tb]
            for vb in others:
                tr_names = [b for b in others if b != vb]
                tr_X = np.vstack([batteries[b]["features"][seq_len - 1 :, feat_idx] for b in tr_names])
                tr_y = np.concatenate([batteries[b]["rul"][seq_len - 1 :] for b in tr_names])
                va_X = batteries[vb]["features"][seq_len - 1 :, feat_idx]
                va_y = batteries[vb]["rul"][seq_len - 1 :]
                sc = StandardScaler().fit(tr_X)
                reg = Ridge(alpha=alpha).fit(sc.transform(tr_X), tr_y)
                tr_p = np.clip(reg.predict(sc.transform(tr_X)), 0.0, None)
                va_p = np.clip(reg.predict(sc.transform(va_X)), 0.0, None)
                tr_rmses.append(float(np.sqrt(mean_squared_error(tr_y, tr_p))))
                va_rmses.append(float(np.sqrt(mean_squared_error(va_y, va_p))))
        sweep.append({
            "alpha": alpha,
            "train_rmse": round(float(np.mean(tr_rmses)), 3),
            "val_rmse": round(float(np.mean(va_rmses)), 3),
        })
    return sweep


def plot_eda(batteries, results_dir):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]

    for idx, (name, data) in enumerate(batteries.items()):
        caps = data["meta"]["capacity"]
        cyc = np.arange(len(caps))
        axes[0].plot(cyc, caps, label=name, linewidth=1.8, color=colors[idx % len(colors)])

        soh = data["features"][:, 1] * 100.0
        rct_ratio = data["features"][:, 12]
        axes[1].plot(soh, rct_ratio, label=name, linewidth=1.6, alpha=0.85, color=colors[idx % len(colors)])

    axes[0].axhline(1.42, color="black", linestyle="--", linewidth=1.3, label="EOL (1.42 Ah)")
    axes[0].set_title("Capacity Degradation Across Curated 24C Cells")
    axes[0].set_xlabel("Discharge Cycle")
    axes[0].set_ylabel("Discharge Capacity (Ah)")
    axes[0].legend(fontsize=8, ncol=2)
    axes[0].grid(True, alpha=0.3)

    axes[1].invert_xaxis()
    axes[1].set_title("Charge-Transfer Resistance Growth vs. SOH")
    axes[1].set_xlabel("State of Health (% of Initial Capacity)")
    axes[1].set_ylabel("Normalized Rct (Rct / Rct_init)")
    axes[1].legend(fontsize=8, ncol=2)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "fig1_eda_degradation.png"), dpi=300)
    plt.close()


def plot_trajectories(batteries, cnn_preds, ridge_preds, results_dir, seq_len=16):
    names = list(batteries.keys())
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.2))
    axes_flat = axes.flatten()

    for idx, name in enumerate(names):
        ax = axes_flat[idx]
        y_true, y_cnn = cnn_preds[name]
        _, y_ridge = ridge_preds[name]
        cycles = np.arange(seq_len, seq_len + len(y_true))
        m_cnn = compute_metrics(y_true, y_cnn)

        ax.plot(cycles, y_true, label="Actual RUL", color="#111111", linewidth=2.0)
        ax.plot(cycles, y_cnn, label="CNN-BiLSTM-Attn", color="#d62728", linestyle="--", linewidth=1.8)
        ax.plot(cycles, y_ridge, label="Ridge (alpha=10)", color="#1f77b4", linestyle=":", linewidth=1.6)
        ax.fill_between(cycles, y_true, y_cnn, alpha=0.12, color="#d62728")
        ax.set_title(f"{name} | RMSE={m_cnn['RMSE']:.2f}, R2={m_cnn['R2']:.3f}", fontsize=10)
        ax.set_xlabel("Cycle Number")
        ax.set_ylabel("RUL (Cycles)")
        ax.grid(True, alpha=0.3)
        if idx == 0:
            ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "fig2_rul_trajectories.png"), dpi=300)
    plt.close()


def plot_ablation_and_scatter(ablation_summary, cnn_preds, results_dir):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    model_keys = ["ridge", "mlp", "cnn1d", "bilstm", "cnn_bilstm_attn"]
    model_labels = ["Ridge", "MLP", "1D-CNN", "BiLSTM", "CNN-BiLSTM-Attn"]
    feat_keys = ["minimal", "electro_thermal", "full"]
    feat_labels = ["Minimal (4)", "Electro-Thermal (10)", "Full Multi-Modal (14)"]
    bar_colors = ["#9ecae1", "#4292c6", "#08519c"]

    x = np.arange(len(model_keys))
    width = 0.25
    for f_idx, fk in enumerate(feat_keys):
        vals = [ablation_summary[fk][mk]["mean_cell_RMSE"] for mk in model_keys]
        axes[0].bar(x + (f_idx - 1) * width, vals, width, label=feat_labels[f_idx], color=bar_colors[f_idx])

    phys_rmse = ablation_summary["full"]["physics"]["mean_cell_RMSE"]
    axes[0].axhline(phys_rmse, color="#d62728", linestyle="--", linewidth=1.3, label=f"Physics Baseline ({phys_rmse:.2f})")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(model_labels, fontsize=8.5)
    axes[0].set_ylabel("Mean LOBO Test RMSE (Cycles)")
    axes[0].set_title("Held-Out RMSE Across Feature Sets and Models")
    axes[0].legend(fontsize=7.5)
    axes[0].grid(True, axis="y", alpha=0.3)

    all_t = np.concatenate([v[0] for v in cnn_preds.values()])
    all_p = np.concatenate([v[1] for v in cnn_preds.values()])
    m_all = compute_metrics(all_t, all_p)
    lim = max(float(all_t.max()), float(all_p.max())) + 5.0
    axes[1].scatter(all_t, all_p, s=16, alpha=0.55, color="#1f77b4", edgecolors="none")
    axes[1].plot([0, lim], [0, lim], "r--", linewidth=1.5, label="Ideal y = x")
    axes[1].set_xlim(0, lim)
    axes[1].set_ylim(0, lim)
    axes[1].set_xlabel("Actual RUL (Cycles)")
    axes[1].set_ylabel("Predicted RUL (Cycles)")
    axes[1].set_title(f"Pooled LOBO Predictions (RMSE={m_all['RMSE']:.2f}, R2={m_all['R2']:.3f})")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "fig3_ablation_comparison.png"), dpi=300)
    plt.close()


def plot_overfitting_check(ridge_sweep, curve_histories, results_dir):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))

    alphas = [r["alpha"] for r in ridge_sweep]
    tr_r = [r["train_rmse"] for r in ridge_sweep]
    va_r = [r["val_rmse"] for r in ridge_sweep]
    axes[0].semilogx(alphas, tr_r, marker="o", label="Train RMSE", color="#1f77b4")
    axes[0].semilogx(alphas, va_r, marker="s", label="Val RMSE", color="#ff7f0e")
    axes[0].axvline(10.0, color="gray", linestyle="--", linewidth=1.0, label="Chosen alpha=10")
    axes[0].set_title("Ridge Regularization Sweep")
    axes[0].set_xlabel("Alpha (Log Scale)")
    axes[0].set_ylabel("RMSE (Cycles)")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    for ax, mk, title in [
        (axes[1], "bilstm", "BiLSTM Learning Curve"),
        (axes[2], "cnn_bilstm_attn", "CNN-BiLSTM-Attention Learning Curve"),
    ]:
        h = curve_histories[mk]
        ep = np.arange(1, len(h["train_rmse"]) + 1)
        ax.plot(ep, h["train_rmse"], label="Train RMSE", color="#1f77b4", linewidth=1.7)
        ax.plot(ep, h["val_rmse"], label="Val RMSE", color="#ff7f0e", linewidth=1.7)
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("RMSE (Cycles)")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "fig4_overfitting_check.png"), dpi=300)
    plt.close()


def plot_error_analysis(strat_results, mean_attn_profile, results_dir):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))

    stages = ["Early (>80)", "Mid (40-80)", "Late (<40)"]
    maes_cnn = [strat_results["stage"][s]["cnn_bilstm_attn"]["MAE"] for s in stages]
    maes_ridge = [strat_results["stage"][s]["ridge"]["MAE"] for s in stages]
    x = np.arange(len(stages))
    w = 0.34
    axes[0].bar(x - w / 2, maes_ridge, w, label="Ridge (alpha=10)", color="#4292c6")
    axes[0].bar(x + w / 2, maes_cnn, w, label="CNN-BiLSTM-Attn", color="#d62728")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(stages)
    axes[0].set_ylabel("MAE (Cycles)")
    axes[0].set_title("Error Stratification by RUL Stage")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, axis="y", alpha=0.3)

    steps = np.arange(-len(mean_attn_profile) + 1, 1)
    axes[1].bar(steps, mean_attn_profile, color="#2ca02c", alpha=0.85)
    axes[1].set_title("Mean Temporal Attention Weights Over 16-Cycle Window")
    axes[1].set_xlabel("Relative Cycle Offset (0 = Current Cycle)")
    axes[1].set_ylabel("Attention Weight")
    axes[1].grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "fig5_error_analysis.png"), dpi=300)
    plt.close()


def run_all_evaluations(data_dir="data", ckpt_dir="checkpoints", results_dir="results", epochs=100):
    os.makedirs(results_dir, exist_ok=True)
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    audit = audit_dataset(data_dir)
    with open(os.path.join(results_dir, "dataset_audit.json"), "w") as f:
        json.dump(audit, f, indent=2)

    batteries = load_all_batteries(data_dir)
    names = list(batteries.keys())

    cnn_ckpt_metrics = {}
    cnn_preds = {}
    attn_profiles = []
    cnn_all_cap_diffs = []
    cnn_all_true = []
    cnn_all_pred = []

    for tb in names:
        ckpt_path = os.path.join(ckpt_dir, f"model_test_{tb}.pt")
        bundle = torch.load(ckpt_path, map_location=device, weights_only=False)
        yt, yp, _, cap_diff, mean_attn = predict_fold_bundle(bundle, batteries, tb, device)
        cnn_ckpt_metrics[tb] = compute_metrics(yt, yp)
        cnn_preds[tb] = (yt, yp)
        if mean_attn is not None:
            attn_profiles.append(mean_attn)
        cnn_all_cap_diffs.append(cap_diff)
        cnn_all_true.append(yt)
        cnn_all_pred.append(yp)

    with open(os.path.join(results_dir, "metrics.json"), "w") as f:
        json.dump(cnn_ckpt_metrics, f, indent=2)

    ablation_summary = {}
    curve_histories = {}
    ridge_full_preds = None

    for feat_set in ["minimal", "electro_thermal", "full"]:
        ablation_summary[feat_set] = {}
        phys_overall, phys_cell = eval_physics_baseline(batteries, names)
        ablation_summary[feat_set]["physics"] = phys_overall

        r_overall, r_cell, r_preds = eval_ridge(batteries, names, feature_set=feat_set, alpha=10.0)
        ablation_summary[feat_set]["ridge"] = r_overall
        if feat_set == "full":
            ridge_full_preds = r_preds
            ablation_summary[feat_set]["ridge_per_cell"] = r_cell

        for m_name in ["mlp", "cnn1d", "bilstm", "cnn_bilstm_attn"]:
            if feat_set == "full" and m_name == "cnn_bilstm_attn":
                yt_pool = np.concatenate([cnn_preds[b][0] for b in names])
                yp_pool = np.concatenate([cnn_preds[b][1] for b in names])
                overall = compute_metrics(yt_pool, yp_pool)
                overall["mean_cell_RMSE"] = round(float(np.mean([v["RMSE"] for v in cnn_ckpt_metrics.values()])), 3)
                overall["mean_cell_MAE"] = round(float(np.mean([v["MAE"] for v in cnn_ckpt_metrics.values()])), 3)
                overall["mean_cell_R2"] = round(float(np.mean([v["R2"] for v in cnn_ckpt_metrics.values()])), 4)
                ablation_summary[feat_set][m_name] = overall
                ablation_summary[feat_set]["cnn_bilstm_attn_per_cell"] = cnn_ckpt_metrics
                with open(os.path.join(ckpt_dir, "training_history.json"), "r") as hf:
                    th = json.load(hf)
                curve_histories[m_name] = {
                    "train_rmse": np.mean([th[b]["train_rmse"] for b in names], axis=0).tolist(),
                    "val_rmse": np.mean([th[b]["val_rmse"] for b in names], axis=0).tolist(),
                }
                continue

            print(f"Running ablation | features={feat_set} | model={m_name}")
            per_cell = {}
            all_t = []
            all_p = []
            fold_curves = []
            for tb in names:
                bundle, hist = train_nested_lobo_fold(
                    batteries=batteries,
                    names=names,
                    test_battery=tb,
                    model_name=m_name,
                    feature_set=feat_set,
                    epochs=epochs,
                    device=device,
                )
                yt, yp, _, _, _ = predict_fold_bundle(bundle, batteries, tb, device)
                per_cell[tb] = compute_metrics(yt, yp)
                all_t.append(yt)
                all_p.append(yp)
                fold_curves.append(hist)

            overall = compute_metrics(np.concatenate(all_t), np.concatenate(all_p))
            overall["mean_cell_RMSE"] = round(float(np.mean([v["RMSE"] for v in per_cell.values()])), 3)
            overall["mean_cell_MAE"] = round(float(np.mean([v["MAE"] for v in per_cell.values()])), 3)
            overall["mean_cell_R2"] = round(float(np.mean([v["R2"] for v in per_cell.values()])), 4)
            ablation_summary[feat_set][m_name] = overall
            if feat_set == "full":
                ablation_summary[feat_set][f"{m_name}_per_cell"] = per_cell
                curve_histories[m_name] = {
                    "train_rmse": np.mean([h["train_rmse"] for h in fold_curves], axis=0).tolist(),
                    "val_rmse": np.mean([h["val_rmse"] for h in fold_curves], axis=0).tolist(),
                }

    with open(os.path.join(results_dir, "ablation_results.json"), "w") as f:
        json.dump(ablation_summary, f, indent=2)

    ridge_sweep = eval_ridge_alpha_sweep(batteries, names)

    yt_all = np.concatenate(cnn_all_true)
    yp_cnn_all = np.concatenate(cnn_all_pred)
    yp_ridge_all = np.concatenate([ridge_full_preds[b][1] for b in names])
    cd_all = np.concatenate(cnn_all_cap_diffs)

    stage_masks = {
        "Early (>80)": yt_all > 80.0,
        "Mid (40-80)": (yt_all >= 40.0) & (yt_all <= 80.0),
        "Late (<40)": yt_all < 40.0,
    }
    regen_masks = {
        "Normal Fade": cd_all <= 0.015,
        "Regeneration Jump (>0.015Ah)": cd_all > 0.015,
    }

    strat_results = {"stage": {}, "regeneration": {}, "ridge_alpha_sweep": ridge_sweep}
    for s_name, mask in stage_masks.items():
        strat_results["stage"][s_name] = {
            "count": int(np.sum(mask)),
            "ridge": compute_metrics(yt_all[mask], yp_ridge_all[mask]),
            "cnn_bilstm_attn": compute_metrics(yt_all[mask], yp_cnn_all[mask]),
        }
    for r_name, mask in regen_masks.items():
        strat_results["regeneration"][r_name] = {
            "count": int(np.sum(mask)),
            "ridge": compute_metrics(yt_all[mask], yp_ridge_all[mask]),
            "cnn_bilstm_attn": compute_metrics(yt_all[mask], yp_cnn_all[mask]),
        }

    mean_attn_profile = np.mean(np.vstack(attn_profiles), axis=0)
    strat_results["mean_attention_weights"] = [round(float(w), 4) for w in mean_attn_profile]

    with open(os.path.join(results_dir, "error_analysis.json"), "w") as f:
        json.dump(strat_results, f, indent=2)

    plot_eda(batteries, results_dir)
    plot_trajectories(batteries, cnn_preds, ridge_full_preds, results_dir)
    plot_ablation_and_scatter(ablation_summary, cnn_preds, results_dir)
    plot_overfitting_check(ridge_sweep, curve_histories, results_dir)
    plot_error_analysis(strat_results, mean_attn_profile, results_dir)

    print("Primary CNN-BiLSTM-Attention LOBO Results:")
    for bat, m in cnn_ckpt_metrics.items():
        print(f"  {bat}: RMSE={m['RMSE']} | MAE={m['MAE']} | R2={m['R2']}")
    print("Mean LOBO Summary (Full Multi-Modal):")
    for mk in ["physics", "ridge", "mlp", "cnn1d", "bilstm", "cnn_bilstm_attn"]:
        m = ablation_summary["full"][mk]
        print(f"  {mk:16s}: mean_RMSE={m['mean_cell_RMSE']} | mean_MAE={m['mean_cell_MAE']} | mean_R2={m['mean_cell_R2']} | pooled_RMSE={m['RMSE']} | pooled_R2={m['R2']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--ckpt_dir", type=str, default="checkpoints")
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()
    run_all_evaluations(args.data_dir, args.ckpt_dir, args.results_dir, args.epochs)
