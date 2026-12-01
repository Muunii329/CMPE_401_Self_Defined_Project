# Lithium-Ion Battery Remaining Useful Life (RUL) Prediction

## Project Objective
Lithium-ion batteries degrade non-linearly over repeated charge and discharge cycles due to internal electrochemical aging, solid-electrolyte interphase (SEI) growth, and temporary capacity regeneration events. Accurately forecasting a cell's Remaining Useful Life (RUL)—the number of operational cycles remaining before its capacity drops below 70% of its initial rated capacity—is essential for predictive maintenance and safe Battery Management Systems (BMS).

This repository implements an end-to-end deep learning pipeline in PyTorch that parses raw MATLAB (`.mat`) battery cycling logs from the NASA Prognostics Center of Excellence (PCoE) dataset, extracts cycle-level electrical and thermal health indicators, and trains a hybrid **1D CNN – Bidirectional LSTM – Temporal Attention** network to predict RUL across 32 battery cells.

## Model Architecture & Deep Learning Concepts
Rather than relying on a single recurrent or feedforward network, this project combines three complementary sequence-modeling mechanisms:

1. **1D Convolutional Feature Extractor:** Two stacked 1D convolutional layers (`kernel_size=3`, 64 channels) with Batch Normalization and GELU activations scan across a 16-cycle sliding window to capture local capacity fade slopes and short-term sensor correlations.
2. **Bidirectional LSTM (2 Layers):** Processes the extracted feature maps in both forward and backward temporal directions (`hidden_size=64`) with Layer Normalization to capture long-term degradation trends alongside capacity regeneration rebounds.
3. **Temporal Self-Attention Mechanism:** Learns dynamic attention weights over all 16 time steps in the lookback window, allowing the regression head to weight the most informative cycles rather than treating every step equally.
4. **Training & Regularization Pipeline:**
   - **5-Fold Battery-Grouped Cross-Validation:** Splits all 32 valid batteries into 5 disjoint folds so test batteries are completely unseen during training (zero data leakage).
   - **Leak-Free Z-Score Normalization:** Feature means and standard deviations are computed strictly on training folds and applied to held-out test batteries.
   - **Huber Loss (`delta=5.0`) & Gradient Clipping:** Prevents noisy capacity regeneration spikes from destabilizing gradient updates.
   - **AdamW + Cosine Annealing LR:** Decoupled weight decay (`1e-4`) paired with smooth cosine learning rate decay over 100 epochs.

## Repository Structure
- `data/` — Raw NASA PCoE `.mat` battery cycling files.
- `checkpoints/` — Saved PyTorch model weights (`model_fold_0.pt` – `model_fold_4.pt`), fold assignments (`folds.json`), and training/validation loss curves (`training_history.json`).
- `results/` — Evaluation metrics across all 32 batteries (`metrics.json`) and RUL trajectory plots (`rul_predictions.png`).
- `dataset.py` — Parses MATLAB v5 `.mat` structs, filters corrupted/short runs, engineers 13 cycle-level health indicators (discharge capacity, State of Health, cycle-to-cycle capacity delta $\Delta C_k$, voltage/current/temperature statistics, and prior charge cycle profiles), and builds sliding-window datasets.
- `model.py` — Defines the `CNNBiLSTMAttention` network and `TemporalAttention` module.
- `train.py` — Runs 5-fold cross-validation training and saves best model checkpoints.
- `evaluate.py` — Evaluates held-out test batteries, computes RMSE, MAE, and $R^2$, and saves prediction plots.

## Setup & Usage

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the Model
Place your `.mat` files in `data/` and run 5-fold cross-validation:
```bash
python train.py --data_dir data --epochs 100 --seq_len 16 --batch_size 64
```

### 3. Evaluate & Generate Plots
Generate `results/metrics.json` and `results/rul_predictions.png` from the saved checkpoints:
```bash
python evaluate.py --data_dir data --ckpt_dir checkpoints --results_dir results
```

## Experimental Results

The pipeline was evaluated across **32 valid batteries** (`B0005` through `B0056`, excluding runs shorter than the 16-cycle lookback window) using 5-fold battery-grouped cross-validation.

![RUL Predictions](results/rul_predictions.png)

### Overall & Representative Cell Performance

| Battery ID | Operating Profile / Notes | RMSE (Cycles) | MAE (Cycles) | $R^2$ Score |
| :--- | :--- | :---: | :---: | :---: |
| **B0005** | Room temp (24°C), 2A discharge | 17.310 | 15.241 | **0.8336** |
| **B0038** | Variable ambient/load profile | 5.209 | 4.569 | **0.6817** |
| **B0029** | Elevated temp (43°C), 4A discharge | 4.456 | 3.828 | **0.6181** |
| **B0047** | Low temp (4°C), 1A discharge | 4.682 | 3.469 | **0.6102** |
| **B0055** | Low temp (4°C), 2A discharge | 19.614 | 16.485 | **0.3900** |
| **B0039** | Variable ambient/load profile | 8.104 | 7.159 | **0.2296** |
| **B0018** | Room temp (24°C), 2A discharge | 29.914 | 26.749 | **0.2155** |
| **B0045** | Short post-window lifespan | 1.911 | 1.847 | -13.6068 |
| **B0026** | Elevated temp (43°C), 4A discharge | 3.576 | 3.009 | 0.0865 |
| **All 32 Cells (Average)** | **Full Multi-Regime Dataset** | **21.360** | **18.769** | **-8.5659** |

*(Full per-battery metrics for all 32 cells are recorded in `results/metrics.json`.)*

### Key Findings & Error Analysis
1. **Strong Generalization Within Standard Operating Regimes:** On standard room-temperature benchmark cells such as `B0005` ($R^2 = 0.8336$, MAE $= 15.24$ cycles) and well-represented profiles like `B0038`, `B0029`, and `B0047` (MAE between $3.47$ and $4.57$ cycles, $R^2 > 0.61$), the hybrid CNN–BiLSTM–Attention model closely tracks the non-linear degradation trajectory.
2. **Impact of Cross-Regime Variance (Temperature & Load Diversity):** Unlike benchmarks that train and test exclusively on the four room-temperature cells (`B0005`–`B0018`), pooling all 32 NASA batteries mixes cells tested at **4°C, 24°C, and 43°C** with discharge currents ranging from **1A to 4A** and different cutoff voltages. Batteries subjected to extreme cold (`B0051`, `B0053`, `B0054`) or aggressive 4A loads (`B0033`, `B0034`, `B0036`) exhibit markedly faster capacity fade than the training average, leading to higher cycle errors on those outliers.
3. **Interpreting Negative $R^2$ on Short-Horizon Cells:** Several cells (such as `B0045` with MAE $= 1.85$ cycles and `B0027` with MAE $= 4.32$ cycles) achieve very low absolute cycle errors yet show negative $R^2$ values. Because these cells reach their 70% End-of-Life threshold shortly after the initial 16-cycle lookback window, the ground-truth RUL variance ($\text{SS}_{\text{tot}}$) across the remaining evaluation points is very small, making $R^2 = 1 - \text{SS}_{\text{res}}/\text{SS}_{\text{tot}}$ highly sensitive to minor cycle offsets.
4. **Future Improvements:** Conditioning the network explicitly on ambient chamber temperature and discharge C-rate—or training regime-specific sub-models—would substantially reduce cross-temperature variance on cold-chamber cells (`B0049`–`B0056`).
