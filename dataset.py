import glob
import os
import numpy as np
import scipy.io as sio
import torch
from torch.utils.data import Dataset


FEATURE_NAMES = [
    "cap_margin",
    "soh",
    "cycle_idx",
    "cum_fade_rate",
    "dur_ratio",
    "cc_ratio_init",
    "cc_frac",
    "dis_temp_delta",
    "dis_v_mean_delta",
    "dcap_5",
    "dcap_10",
    "re_ratio",
    "rct_ratio",
    "chg_temp_delta",
]

FEATURE_SETS = {
    "minimal": [0, 1, 2, 3],
    "electro_thermal": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    "full": list(range(14)),
}

CURATED_CELLS = ["B0005", "B0006", "B0007", "B0018", "B0033", "B0034"]


def inspect_mat_file(filepath):
    mat = sio.loadmat(filepath, squeeze_me=True, struct_as_record=False)
    keys = [k for k in mat.keys() if not k.startswith("__")]
    print(f"File: {os.path.basename(filepath)} | Top-level keys: {keys}")
    for k in keys:
        obj = mat[k]
        print(f"  Key '{k}': type={type(obj)}, shape={getattr(obj, 'shape', 'scalar')}")
    return mat


def audit_dataset(data_dir, min_cycles=45, eol_cap=1.42):
    mat_files = sorted(glob.glob(os.path.join(data_dir, "*.mat")))
    audit = []
    for path in mat_files:
        name = os.path.splitext(os.path.basename(path))[0]
        mat = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
        keys = [k for k in mat.keys() if not k.startswith("__")]
        root = mat[keys[0]]
        cycles = np.atleast_1d(getattr(root, "cycle", root))
        caps = []
        ambs = []
        currs = []
        empty_caps = 0
        for c in cycles:
            if str(getattr(c, "type", "")).strip().lower() == "discharge":
                d = getattr(c, "data", None)
                if d is None or not hasattr(d, "Capacity"):
                    continue
                arr = np.atleast_1d(d.Capacity)
                if arr.size == 0:
                    empty_caps += 1
                    continue
                cap = float(arr[0])
                if np.isfinite(cap) and cap > 0:
                    caps.append(cap)
                    ambs.append(float(getattr(c, "ambient_temperature", np.nan)))
                    i_arr = np.atleast_1d(getattr(d, "Current_measured", [0.0])).astype(float)
                    currs.append(abs(float(np.nanmean(i_arr))))
        caps_arr = np.array(caps, dtype=float)
        amb_med = float(np.nanmedian(ambs)) if ambs else np.nan
        status = "included"
        reason = "Valid 24C 2A run-to-failure trajectory"
        if name not in CURATED_CELLS:
            status = "excluded"
            if len(caps_arr) < min_cycles:
                reason = f"Truncated/crashed run ({len(caps_arr)} valid discharge cycles)"
            elif amb_med < 15.0 or amb_med > 35.0:
                reason = f"Non-room ambient temperature ({amb_med:.0f}C)"
            elif np.min(caps_arr) > eol_cap + 0.05:
                reason = f"Stopped before 1.42Ah EOL ({np.min(caps_arr):.2f}Ah min)"
            elif np.sum(caps_arr < 1.0) > 5:
                reason = "Mid-test high-current anomaly cycles"
            else:
                reason = "Inconsistent load/test protocol"
        audit.append({
            "battery": name,
            "valid_cycles": int(len(caps_arr)),
            "empty_capacity_records": int(empty_caps),
            "ambient_c": None if np.isnan(amb_med) else round(amb_med, 1),
            "max_cap": round(float(np.max(caps_arr)), 3) if len(caps_arr) else None,
            "min_cap": round(float(np.min(caps_arr)), 3) if len(caps_arr) else None,
            "status": status,
            "reason": reason,
        })
    return audit


def extract_battery_features(filepath, eol_cap=1.42, sustain_cycles=5):
    mat = sio.loadmat(filepath, squeeze_me=True, struct_as_record=False)
    keys = [k for k in mat.keys() if not k.startswith("__")]
    root = mat[keys[0]]

    cycles = getattr(root, "cycle", root)
    rows = []
    last_cc_dur = 1500.0
    last_cv_dur = 3000.0
    last_chg_trise = 1.0
    last_re = np.nan
    last_rct = np.nan

    for c in np.atleast_1d(cycles):
        c_type = str(getattr(c, "type", "")).strip().lower()
        data = getattr(c, "data", None)
        if data is None:
            continue

        if c_type == "impedance":
            if hasattr(data, "Re"):
                re_val = float(np.real(np.atleast_1d(data.Re)[0])) if np.atleast_1d(data.Re).size else np.nan
                if np.isfinite(re_val) and re_val > 0:
                    last_re = re_val
            if hasattr(data, "Rct"):
                rct_val = float(np.real(np.atleast_1d(data.Rct)[0])) if np.atleast_1d(data.Rct).size else np.nan
                if np.isfinite(rct_val) and rct_val > 0:
                    last_rct = rct_val

        elif c_type == "charge":
            v = np.atleast_1d(getattr(data, "Voltage_measured", [4.2])).astype(float)
            t = np.atleast_1d(getattr(data, "Temperature_measured", [24.0])).astype(float)
            tm = np.atleast_1d(getattr(data, "Time", [0.0])).astype(float)
            if len(tm) > 1 and len(v) == len(tm) and np.any(np.isfinite(v)):
                cc_mask = v < 4.18
                last_cc_dur = float(tm[cc_mask][-1] - tm[0]) if np.any(cc_mask) else 0.0
                last_cv_dur = max(0.0, float(tm[-1] - tm[0]) - last_cc_dur)
                if np.any(np.isfinite(t)) and np.isfinite(t[0]):
                    last_chg_trise = float(np.nanmax(t) - t[0])

        elif c_type == "discharge":
            if not hasattr(data, "Capacity"):
                continue
            cap_arr = np.atleast_1d(data.Capacity)
            if cap_arr.size == 0:
                continue
            cap = float(cap_arr[0])
            if not np.isfinite(cap) or cap <= 0.5:
                continue
            if cap < 1.35 and len(rows) < 10:
                continue

            v = np.atleast_1d(getattr(data, "Voltage_measured", [3.5])).astype(float)
            t = np.atleast_1d(getattr(data, "Temperature_measured", [24.0])).astype(float)
            tm = np.atleast_1d(getattr(data, "Time", [0.0])).astype(float)

            dur = float(tm[-1] - tm[0]) if len(tm) > 1 else 0.0
            t_rise = float(np.nanmax(t) - t[0]) if np.any(np.isfinite(t)) and np.isfinite(t[0]) else 0.0
            v_mean = float(np.nanmean(v)) if np.any(np.isfinite(v)) else 3.5

            rows.append([
                cap,
                v_mean,
                t_rise,
                dur,
                last_cc_dur,
                last_cv_dur,
                last_chg_trise,
                last_re,
                last_rct,
            ])

    arr = np.array(rows, dtype=np.float32)
    for col in [7, 8]:
        valid = np.where(np.isfinite(arr[:, col]))[0]
        if len(valid) > 0:
            arr[: valid[0], col] = arr[valid[0], col]
        else:
            arr[:, col] = 1.0
    arr = np.nan_to_num(arr, nan=0.0)

    hits = [
        k
        for k in range(15, len(arr) - sustain_cycles + 1)
        if np.all(arr[k : k + sustain_cycles, 0] <= eol_cap)
    ]
    eol_cycle = hits[0] if hits else len(arr) - 1
    arr = arr[: eol_cycle + 1]
    n = len(arr)
    rul = np.arange(n - 1, -1, -1, dtype=np.float32)

    init_cap = float(np.median(arr[:3, 0]))
    init_vm = float(np.median(arr[:3, 1]))
    init_tr = float(np.median(arr[:3, 2]))
    init_dur = max(float(np.median(arr[:3, 3])), 1.0)
    init_cc = max(float(np.median(arr[:3, 4])), 1.0)
    init_ct = float(np.median(arr[:3, 6]))
    init_re = max(float(np.median(arr[:3, 7])), 1e-4)
    init_rct = max(float(np.median(arr[:3, 8])), 1e-4)

    cap_margin = (arr[:, 0] - eol_cap).reshape(-1, 1)
    soh = (arr[:, 0] / init_cap).reshape(-1, 1)
    cyc = np.arange(n, dtype=np.float32).reshape(-1, 1)
    cum_fade_rate = ((init_cap - arr[:, 0]).reshape(-1, 1) / np.maximum(cyc, 1.0))

    dur_ratio = (arr[:, 3] / init_dur).reshape(-1, 1)
    cc_ratio_init = (arr[:, 4] / init_cc).reshape(-1, 1)
    cc_frac = (arr[:, 4] / np.maximum(arr[:, 4] + arr[:, 5], 1.0)).reshape(-1, 1)
    dis_temp_delta = (arr[:, 2] - init_tr).reshape(-1, 1)
    dis_v_mean_delta = (arr[:, 1] - init_vm).reshape(-1, 1)

    dcap_5 = np.zeros((n, 1), dtype=np.float32)
    dcap_10 = np.zeros((n, 1), dtype=np.float32)
    for k in range(n):
        j5 = max(0, k - 5)
        j10 = max(0, k - 10)
        dcap_5[k, 0] = (arr[k, 0] - arr[j5, 0]) / max(1, k - j5)
        dcap_10[k, 0] = (arr[k, 0] - arr[j10, 0]) / max(1, k - j10)

    re_ratio = (arr[:, 7] / init_re).reshape(-1, 1)
    rct_ratio = (arr[:, 8] / init_rct).reshape(-1, 1)
    chg_temp_delta = (arr[:, 6] - init_ct).reshape(-1, 1)

    features = np.hstack([
        cap_margin,
        soh,
        cyc,
        cum_fade_rate,
        dur_ratio,
        cc_ratio_init,
        cc_frac,
        dis_temp_delta,
        dis_v_mean_delta,
        dcap_5,
        dcap_10,
        re_ratio,
        rct_ratio,
        chg_temp_delta,
    ]).astype(np.float32)

    raw_meta = {
        "capacity": arr[:, 0].copy(),
        "re": arr[:, 7].copy(),
        "rct": arr[:, 8].copy(),
        "init_cap": init_cap,
        "eol_cap": float(eol_cap),
    }
    return features, rul, raw_meta


def load_all_batteries(data_dir, eol_cap=1.42, battery_names=None):
    target_names = CURATED_CELLS if battery_names is None else battery_names
    batteries = {}
    for name in target_names:
        path = os.path.join(data_dir, f"{name}.mat")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Expected battery file not found: {path}")
        feats, rul, raw_meta = extract_battery_features(path, eol_cap=eol_cap)
        batteries[name] = {"features": feats, "rul": rul, "meta": raw_meta}
    return batteries


class BatteryRULDataset(Dataset):
    def __init__(
        self,
        battery_dict,
        battery_names,
        seq_len=16,
        feature_indices=None,
        mean=None,
        std=None,
    ):
        self.seq_len = seq_len
        self.feature_indices = (
            list(range(battery_dict[battery_names[0]]["features"].shape[1]))
            if feature_indices is None
            else feature_indices
        )
        all_X = []
        all_y = []
        all_cap = []
        all_cap_diff = []

        raw_train_feats = [
            battery_dict[b]["features"][:, self.feature_indices] for b in battery_names
        ]
        if mean is None or std is None:
            concat = np.vstack(raw_train_feats)
            self.mean = concat.mean(axis=0, keepdims=True)
            self.std = concat.std(axis=0, keepdims=True) + 1e-6
        else:
            self.mean = mean
            self.std = std

        for name in battery_names:
            feats = (
                battery_dict[name]["features"][:, self.feature_indices] - self.mean
            ) / self.std
            rul = battery_dict[name]["rul"]
            caps = battery_dict[name]["meta"]["capacity"]
            cap_diffs = np.diff(caps, prepend=caps[0])
            for i in range(len(feats) - seq_len + 1):
                end_idx = i + seq_len - 1
                all_X.append(feats[i : i + seq_len])
                all_y.append(rul[end_idx])
                all_cap.append(caps[end_idx])
                all_cap_diff.append(cap_diffs[end_idx])

        self.X = torch.tensor(np.array(all_X), dtype=torch.float32)
        self.y = torch.tensor(np.array(all_y), dtype=torch.float32).unsqueeze(-1)
        self.cap = np.array(all_cap, dtype=np.float32)
        self.cap_diff = np.array(all_cap_diff, dtype=np.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]
