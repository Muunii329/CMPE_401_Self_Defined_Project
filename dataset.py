import glob
import os
import numpy as np
import scipy.io as sio
import torch
from torch.utils.data import Dataset


def inspect_mat_file(filepath):
    mat = sio.loadmat(filepath, squeeze_me=True, struct_as_record=False)
    keys = [k for k in mat.keys() if not k.startswith("__")]
    print(f"File: {os.path.basename(filepath)} | Top-level keys: {keys}")
    for k in keys:
        obj = mat[k]
        print(f"  Key '{k}': type={type(obj)}, shape={getattr(obj, 'shape', 'scalar')}")
    return mat


def _safe_array(obj, attr):
    val = getattr(obj, attr, None)
    if val is None:
        return np.array([], dtype=np.float64)
    arr = np.atleast_1d(val).astype(np.float64)
    return arr[np.isfinite(arr)]


def extract_battery_features(filepath, eol_ratio=0.70):
    mat = sio.loadmat(filepath, squeeze_me=True, struct_as_record=False)
    keys = [k for k in mat.keys() if not k.startswith("__")]
    if not keys:
        return None, None
    root = mat[keys[0]]

    cycles = getattr(root, "cycle", root)
    records = []
    last_charge_v = 0.0
    last_charge_i = 0.0
    last_charge_t = 0.0
    last_charge_dur = 0.0

    for c in np.atleast_1d(cycles):
        c_type = str(getattr(c, "type", "")).strip().lower()
        data = getattr(c, "data", None)
        if data is None:
            continue

        if c_type == "charge":
            v = _safe_array(data, "Voltage_measured")
            i = _safe_array(data, "Current_measured")
            t = _safe_array(data, "Temperature_measured")
            tm = _safe_array(data, "Time")
            if v.size > 0:
                last_charge_v = float(np.mean(v))
            if i.size > 0:
                last_charge_i = float(np.mean(i))
            if t.size > 0:
                last_charge_t = float(np.max(t))
            if tm.size > 1:
                last_charge_dur = float(tm[-1] - tm[0])

        elif c_type == "discharge":
            cap_arr = _safe_array(data, "Capacity")
            if cap_arr.size == 0:
                continue
            cap = float(cap_arr[0])
            if not np.isfinite(cap) or cap <= 0:
                continue

            v = _safe_array(data, "Voltage_measured")
            i = _safe_array(data, "Current_measured")
            t = _safe_array(data, "Temperature_measured")
            tm = _safe_array(data, "Time")
            if v.size == 0 or i.size == 0 or t.size == 0:
                continue

            v_mean = float(np.mean(v))
            v_min = float(np.min(v))
            i_mean = float(np.mean(i))
            t_mean = float(np.mean(t))
            t_max = float(np.max(t))
            dis_dur = float(tm[-1] - tm[0]) if tm.size > 1 else 0.0

            records.append([
                cap,
                v_mean,
                v_min,
                i_mean,
                t_mean,
                t_max,
                dis_dur,
                last_charge_v,
                last_charge_i,
                last_charge_t,
                last_charge_dur,
            ])

    if not records:
        return None, None

    features = np.array(records, dtype=np.float32)
    initial_cap = features[0, 0]
    eol_threshold = initial_cap * eol_ratio

    eol_indices = np.where(features[:, 0] <= eol_threshold)[0]
    eol_cycle = int(eol_indices[0]) if len(eol_indices) > 0 else len(features) - 1

    features = features[: eol_cycle + 1]
    total_cycles = len(features)
    rul = np.arange(total_cycles - 1, -1, -1, dtype=np.float32)

    soh = (features[:, 0] / initial_cap).reshape(-1, 1)
    cap_diff = np.diff(features[:, 0], prepend=features[0, 0]).reshape(-1, 1)
    features = np.hstack([features, soh, cap_diff])
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

    return features, rul


def load_all_batteries(data_dir, eol_ratio=0.70, min_cycles=16):
    mat_files = sorted(glob.glob(os.path.join(data_dir, "*.mat")))
    if not mat_files:
        raise FileNotFoundError(f"No .mat files found in {data_dir}")

    batteries = {}
    skipped = []
    for path in mat_files:
        name = os.path.splitext(os.path.basename(path))[0]
        feats, rul = extract_battery_features(path, eol_ratio=eol_ratio)
        if feats is None or len(feats) < min_cycles:
            skipped.append(name)
            continue
        batteries[name] = {"features": feats, "rul": rul}

    if skipped:
        print(f"Skipped {len(skipped)} short/invalid files (<{min_cycles} valid cycles): {skipped}")
    if not batteries:
        raise ValueError("No valid batteries met the minimum cycle length requirement.")
    return batteries


class BatteryRULDataset(Dataset):
    def __init__(self, battery_dict, battery_names, seq_len=16, mean=None, std=None):
        self.seq_len = seq_len
        all_X = []
        all_y = []

        raw_train_feats = [battery_dict[b]["features"] for b in battery_names]
        if mean is None or std is None:
            concat = np.vstack(raw_train_feats)
            self.mean = concat.mean(axis=0, keepdims=True)
            self.std = np.where(concat.std(axis=0, keepdims=True) < 1e-6, 1.0, concat.std(axis=0, keepdims=True))
        else:
            self.mean = mean
            self.std = std

        for name in battery_names:
            feats = (battery_dict[name]["features"] - self.mean) / self.std
            feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
            rul = battery_dict[name]["rul"]
            for i in range(len(feats) - seq_len + 1):
                all_X.append(feats[i : i + seq_len])
                all_y.append(rul[i + seq_len - 1])

        if not all_X:
            raise ValueError(f"No sliding windows created for batteries {battery_names} with seq_len={seq_len}")

        self.X = torch.tensor(np.array(all_X), dtype=torch.float32)
        self.y = torch.tensor(np.array(all_y), dtype=torch.float32).unsqueeze(-1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]
