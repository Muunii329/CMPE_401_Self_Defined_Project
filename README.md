# Lithium-Ion Battery Remaining Useful Life (RUL) Prediction

CMPE 401 Self-Defined Project

## Project Objective
Lithium-ion batteries do not degrade in a straight line. Over repeated charge and discharge cycles, internal resistance rises, active lithium is lost, and resting periods between tests can temporarily restore part of the lost capacity. Predicting Remaining Useful Life (RUL), defined here as the number of discharge cycles left before a cell drops to a sustained 1.42 Ah end-of-life (EOL) threshold (roughly 30% fade from the 2.0 Ah rated capacity), is important for battery management systems and preventive maintenance.

This repository predicts RUL directly from historical NASA PCoE cycling logs (`.mat` files) without leaking future test-cell measurements into training, scaling, or early stopping.

## Dataset Audit and Curation
Although `data/` contains 34 NASA battery files (`B0005` through `B0056`), inspecting all of them revealed that 28 files are unsuitable for unified room-temperature RUL modeling:
- `B0025` to `B0028` (28 cycles) and `B0029` to `B0032` (40 cycles) stopped early while capacity was still between 1.56 Ah and 1.77 Ah, well above EOL.
- `B0036` stopped at 1.559 Ah (20% fade) without reaching 1.42 Ah.
- `B0038` to `B0048` and `B0053` to `B0056` were tested at elevated (44C) or cold (4C) chamber temperatures or under mid-test 4A load switches that caused sharp cutoff drops.
- `B0049` to `B0052` terminated early after control software crashes (only 4 valid discharge cycles in `B0052` and empty `Capacity` arrays in `B0050`).

After excluding those 28 files (full per-file log in [dataset_audit.json](results/dataset_audit.json)), six consistent 24C, 2A run-to-failure cells remain: `B0005` (122 cycles), `B0006` (106 cycles), `B0007` (160 cycles), `B0018` (93 cycles), `B0033` (109 cycles), and `B0034` (75 cycles), totaling 665 cycles and 575 sliding 16-cycle windows.

## Model Architecture and Deep Learning Concepts
The primary model (`CNNBiLSTMAttention`, 50,946 parameters) combines several core deep learning components for multivariate time-series regression:
1. **1D Convolutional Feature Extractor**: Two stacked `Conv1d` layers (`kernel_size=3`, 32 channels) with Batch Normalization, GELU activations, and dropout (0.3) learn local degradation slopes across each 16-cycle lookback window.
2. **Two-Layer Bidirectional LSTM**: Processes the convolved sequence in forward and backward directions (`hidden_size=32` per direction) followed by Layer Normalization to capture both long-term capacity fade and short-term capacity regeneration spikes.
3. **Temporal Self-Attention**: Computes learned softmax weights over the 16 time steps so the regression head can weight informative anchor cycles rather than relying only on the final hidden state.
4. **Leak-Free Training and Regularization**:
   - **Nested Leave-One-Battery-Out (LOBO) CV**: For each held-out test battery, the remaining five batteries form five inner splits (four training cells and one validation cell). Standardization parameters (`mean`, `std`) and early-stopping checkpoints come strictly from those inner splits, never from the test battery.
   - **Huber Loss and Gradient Clipping**: `HuberLoss(delta=5.0)` and `clip_grad_norm_(max_norm=1.0)` prevent sudden capacity regeneration jumps from destabilizing gradients.
   - **AdamW + Cosine Annealing**: Trained for 100 epochs per inner split (`lr=2e-3`, `weight_decay=1e-3`, `batch_size=64`) and ensembled across the five inner models.

## Bug Fixes Made Over the Initial Repository
Several bugs in the original repository were identified and fixed before running the final experiments:
1. **Empty and malformed MATLAB records (`dataset.py`)**: Added bounds and `NaN` checks for empty `Capacity` arrays (`B0050`), skipped early low-current conditioning cycles, and replaced raw cell-specific offsets (such as differing cutoff voltages from 2.0V to 2.7V and initial capacities from 1.65 Ah to 2.03 Ah) with baseline-normalized health indicators referenced to each cell's first three healthy cycles.
2. **Test-set leakage (`train.py`)**: The original `train.py` passed `val_names=[test_battery]` into `train_one_fold`, selecting checkpoints directly on the held-out test battery. Replacing this with Nested LOBO cross-validation eliminated test leakage completely.
3. **Evaluation and reporting gaps (`evaluate.py`)**: Fixed figure sizing, added five baselines and ablation models (`Physics Extrapolation`, `Ridge`, `MLP`, `1D-CNN`, `BiLSTM`), added three nested feature sets (`minimal` with 4 features, `electro_thermal` with 10, `full` with 14), and added lifecycle-stage and regeneration-jump error stratification.

## Repository Structure
- `dataset.py`: Audits `.mat` logs, extracts 14 causal baseline-normalized features, and builds sliding-window PyTorch datasets.
- `model.py`: Defines `TemporalAttention`, `CNNBiLSTMAttention`, and ablation architectures (`CNN1DRegressor`, `BiLSTMRegressor`, `MLPRegressor`).
- `train.py`: Runs leak-free Nested LOBO training and saves fold ensemble checkpoints to `checkpoints/`.
- `evaluate.py`: Evaluates saved checkpoints, runs the feature-set and architecture ablations, performs over/underfitting and error stratification checks, and writes metrics and figures to `results/`.
- `checkpoints/`: Saved Nested LOBO PyTorch ensemble checkpoints (`model_test_*.pt`) and `training_history.json`.
- `results/`: Exported metrics (`metrics.json`, `ablation_results.json`, `error_analysis.json`, `dataset_audit.json`) and five summary plots.
- `report/CMPE_401_Battery_RUL_Report.pdf`: Final IEEE-style two-column technical report (generated via `report/generate_report.py`).

## Usage Instructions

### 1. Install Dependencies
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Train the Primary Model
```bash
python train.py --epochs 100 --batch_size 64 --lr 0.002 --weight_decay 0.001
```
To inspect the raw MATLAB file keys only:
```bash
python train.py --inspect_only
```

### 3. Evaluate, Run Ablations, and Generate Plots
```bash
python evaluate.py --epochs 100
```
Outputs are written to `results/metrics.json`, `results/ablation_results.json`, `results/error_analysis.json`, and `results/fig1_*.png` through `results/fig5_*.png`.

## Key Findings
Across the six held-out test batteries on the full 14-feature set, `CNNBiLSTMAttention` achieves the lowest mean per-cell error and highest mean R2 among all six evaluated model families:

| Model | Mean Cell RMSE (Cycles) | Mean Cell MAE (Cycles) | Mean Cell R2 | Pooled RMSE | Pooled R2 |
| --- | :---: | :---: | :---: | :---: | :---: |
| Physics Extrapolation | 35.94 | 24.52 | -1.090 | 39.88 | -0.396 |
| MLP (64-32) | 23.74 | 20.15 | 0.103 | 29.49 | 0.237 |
| 1D-CNN | 21.41 | 18.73 | 0.260 | 26.22 | 0.397 |
| Ridge (alpha=10) | 19.19 | 17.59 | 0.501 | 21.82 | 0.582 |
| BiLSTM (2-layer) | 16.18 | 14.90 | 0.646 | 21.16 | 0.607 |
| **CNN-BiLSTM-Attention** | **15.58** | **14.08** | **0.685** | **21.89** | **0.580** |

Per-battery LOBO results for `CNNBiLSTMAttention` (`B0005` through `B0034`):
- `B0005`: RMSE = 14.78, MAE = 13.85, R2 = 0.771
- `B0006`: RMSE = 6.67, MAE = 5.97, R2 = 0.936
- `B0007`: RMSE = 38.62, MAE = 35.56, R2 = 0.149
- `B0018`: RMSE = 12.21, MAE = 11.72, R2 = 0.706
- `B0033`: RMSE = 13.15, MAE = 10.01, R2 = 0.765
- `B0034`: RMSE = 8.03, MAE = 7.37, R2 = 0.785

Main takeaways:
- Adding electro-thermal charge/discharge indicators and EIS resistance ratios improves sequence models substantially (cutting `CNNBiLSTMAttention` mean RMSE from 17.07 to 15.58 cycles), whereas a flat `MLP` overfits when extra features are added (mean RMSE worsens from 17.86 to 23.74).
- On cycles with positive capacity regeneration jumps (`delta_cap > +0.015 Ah`, n = 59), `CNNBiLSTMAttention` cuts MAE by 35% compared to Ridge regression (11.64 vs. 17.92 cycles) because temporal convolution and attention smooth transient spikes against earlier anchor cycles.
- The main performance ceiling occurs in early life (`RUL > 80` cycles) on `B0007`, whose 160-cycle lifespan exceeds all other cells in the training folds (75 to 122 cycles).
