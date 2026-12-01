# CMPE_401_Self_Defined_Project
# Lithium-Ion Battery Remaining Useful Life (RUL) Prediction

## Project Objective
Lithium-ion batteries degrade non-linearly over repeated charge and discharge cycles due to internal electrochemical aging and temporary capacity regeneration events. Accurately forecasting a cell's Remaining Useful Life (RUL)—the number of operational cycles remaining before its capacity drops below 70% of its initial rated capacity—is critical for predictive maintenance and safe battery management systems.

This repository implements an end-to-end deep learning pipeline that ingests raw MATLAB (`.mat`) battery cycling logs, extracts cycle-level electrical and thermal health indicators, and trains a hybrid **1D CNN – Bidirectional LSTM – Temporal Attention** network to predict RUL.

## Model Architecture & Deep Learning Concepts
Rather than relying on a single recurrent or feedforward layer, this project uses a multi-stage hybrid architecture designed specifically for multivariate time-series prognostics:

1. **1D Convolutional Feature Extractor:** Two stacked 1D convolutional layers (`kernel_size=3`) with Batch Normalization and GELU activations scan across a 16-cycle sliding window to capture local degradation slopes and short-term sensor correlations.
2. **Bidirectional LSTM (2 Layers):** Processes the extracted feature maps in both forward and backward temporal directions to model long-term capacity fade alongside sudden capacity regeneration spikes.
3. **Temporal Self-Attention Mechanism:** Learns dynamic attention weights over all 16 time steps in the lookback window, allowing the regressor to focus on the most informative cycles rather than treating every step equally.
4. **Regularization & Optimization:**
   - **Leave-One-Battery-Out Cross-Validation:** Ensures zero data leakage between training and test cells.
   - **Leak-Free Scaling:** Z-score normalization parameters (`mean`, `std`) are computed strictly on training batteries and applied to the held-out test battery.
   - **Huber Loss & Gradient Clipping:** Stabilizes training against noisy capacity regeneration outliers.
   - **AdamW + Cosine Annealing LR:** Decoupled weight decay with smooth learning rate decay over 150 epochs.

## Repository Structure
- `dataset.py` — Parses MATLAB v5 `.mat` structs, computes 13 cycle-level health features (discharge capacity, State of Health, cycle-to-cycle capacity delta, voltage/current/temperature statistics, and charge/discharge durations), and builds sliding-window PyTorch datasets.
- `model.py` — Defines the `CNNBiLSTMAttention` neural network and `TemporalAttention` module.
- `train.py` — Runs Leave-One-Battery-Out training, saves the best model checkpoints (`checkpoints/`), and logs training/validation loss curves.
- `evaluate.py` — Loads trained checkpoints, computes RMSE, MAE, and $R^2$ scores (`results/metrics.json`), and generates RUL trajectory plots (`results/rul_predictions.png`).

## Setup & Usage

### 1. Install Dependencies
```bash
pip install -r requirements.txt
