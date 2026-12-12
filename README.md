# Lithium-Ion Battery Remaining Useful Life (RUL) Prediction

CMPE 401 Self-Defined Project

# Project Objective

Lithium-ion batteries do not lose capacity at a constant rate. As they go through repeated charge and discharge cycles, their internal resistance increases and some active lithium is lost. However, resting between tests can sometimes cause a temporary recovery in measured capacity.

In this project, I focus on predicting the Remaining Useful Life (RUL) of lithium-ion batteries. RUL is defined as the number of discharge cycles remaining before a battery reaches a sustained end-of-life (EOL) capacity of 1.42 Ah. This represents roughly 30% capacity loss from the rated capacity of 2.0 Ah.

I use historical NASA PCoE battery cycling data stored in `.mat` files. The main goal is to predict how many cycles a battery has left using its previous measurements, without using information from the battery being tested during training, data scaling, or early stopping.

## Dataset Audit and Curation

The `data/` folder contains 34 NASA battery files, ranging from `B0005` to `B0056`. After inspecting the data, I excluded 28 files because they were not suitable for building a consistent room-temperature RUL prediction model.

The main reasons for excluding these files were:

- `B0025` to `B0028` (28 cycles) and `B0029` to `B0032` (40 cycles) stopped testing early. Their capacities were still between 1.56 Ah and 1.77 Ah, which is above the EOL threshold.
- `B0036` stopped at 1.559 Ah (20% capacity loss) without reaching the 1.42 Ah threshold.
- `B0038` to `B0048` and `B0053` to `B0056` were tested at different temperatures (44°C or 4°C), or their discharge current was changed to 4A during testing. These changes caused sudden drops in measured capacity.
- `B0049` to `B0052` stopped early because of software problems. For example, `B0052` only had 4 valid discharge cycles, while `B0050` had empty `Capacity` arrays.

After excluding these 28 files, I kept six batteries. All six were tested at 24°C and 2A and completed their run-to-failure tests.

| Battery | Discharge Cycles |
|---|---:|
| B0005 | 122 |
| B0006 | 106 |
| B0007 | 160 |
| B0018 | 93 |
| B0033 | 109 |
| B0034 | 75 |
| **Total** | **665** |

These six batteries provide 665 discharge cycles and 575 sliding windows, with each window containing 16 consecutive cycles.

A complete record of my dataset inspection and exclusions is available in `results/dataset_audit.json`.

## Model Architecture and Deep Learning Concepts

The main model is called `CNNBiLSTMAttention`. It has 50,946 trainable parameters and combines three deep learning methods to process battery time-series data.

**1. 1D Convolutional Feature Extractor**

The model starts with two `Conv1d` layers, each using a kernel size of 3 and 32 channels. I also use Batch Normalization, GELU activation functions, and dropout (0.3).

These layers help the model identify local patterns in battery degradation, such as capacity changes across consecutive cycles.

**2. Two-Layer Bidirectional LSTM**

The next part is a two-layer Bidirectional LSTM with a hidden size of 32 in each direction.

Unlike a regular LSTM, a bidirectional LSTM processes the sequence in both forward and backward directions. This helps the model recognize patterns across the entire 16-cycle window, including long-term capacity loss and short-term capacity recovery.

I also apply Layer Normalization after the LSTM to help stabilize the model.

**3. Temporal Self-Attention**

The attention layer uses softmax to assign a learned weight to each of the 16 time steps.

This allows the model to focus more on cycles that contain useful information instead of relying only on the final LSTM output.

**4. Training and Regularization**

I used several techniques to make training more reliable and prevent data leakage.

- **Nested Leave-One-Battery-Out (LOBO) Cross-Validation:** Each experiment holds out one battery for testing. The remaining five batteries are used for training and validation. I create five inner splits, with four batteries used for training and one for validation in each split. Data scaling parameters (`mean`, `std`) and early-stopping checkpoints are calculated using only the training and validation batteries. The held-out test battery is never used during these steps.
- **Huber Loss and Gradient Clipping:** I use `HuberLoss(delta=5.0)` to reduce the effect of sudden capacity changes. Gradient clipping with `max_norm=1.0` also helps prevent large gradients from destabilizing training.
- **AdamW and Cosine Annealing:** The model uses AdamW with a learning rate of `2e-3` and weight decay of `1e-3`. Cosine Annealing adjusts the learning rate during training. Each inner split is trained for 100 epochs with a batch size of 64.
- **Ensemble Prediction:** I combine the five trained inner models to produce the final prediction for each held-out battery.

## Repository Structure

I organized the project into the following files and folders:

- `dataset.py`: Reads and checks the NASA `.mat` files, extracts 14 baseline-normalized features, and creates sliding-window datasets for PyTorch.
- `model.py`: Contains the main `CNNBiLSTMAttention` model, the `TemporalAttention` layer, and the alternative models used for comparison (`CNN1DRegressor`, `BiLSTMRegressor`, and `MLPRegressor`).
- `train.py`: Handles Nested LOBO training and saves the trained ensemble checkpoints in `checkpoints/`.
- `evaluate.py`: Loads the saved models, evaluates their performance, compares features and architectures, analyzes prediction errors, and generates plots.
- `checkpoints/`: Stores the trained Nested LOBO models (`model_test_*.pt`) and `training_history.json`.
- `results/`: Contains evaluation results (`metrics.json`, `ablation_results.json`, `error_analysis.json`, and `dataset_audit.json`) along with five summary plots.

## Usage Instructions

### 1. Install Dependencies

Create a virtual environment and install the required packages:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Train the Main Model

Run the following command to train the main model:

```bash
python train.py --epochs 100 --batch_size 64 --lr 0.002 --weight_decay 0.001
```

To inspect the available keys in the raw MATLAB files without starting training, run:

```bash
python train.py --inspect_only
```

### 3. Evaluate the Models and Generate Results

After training, run:

```bash
python evaluate.py --epochs 100
```

The evaluation results and plots will be saved in the `results/` folder:

- `metrics.json`
- `ablation_results.json`
- `error_analysis.json`
- `fig1_*.png` through `fig5_*.png`

## Key Findings

The main model, `CNNBiLSTMAttention`, performed best in terms of average per-battery RMSE, MAE, and R² across the six held-out test batteries when using all 14 features.

The following table compares all six model types:

| Model | Mean Cell RMSE (Cycles) | Mean Cell MAE (Cycles) | Mean Cell R² | Pooled RMSE | Pooled R² |
| --- | :---: | :---: | :---: | :---: | :---: |
| Physics Extrapolation | 35.94 | 24.52 | -1.090 | 39.88 | -0.396 |
| MLP (64-32) | 23.74 | 20.15 | 0.103 | 29.49 | 0.237 |
| 1D-CNN | 21.41 | 18.73 | 0.260 | 26.22 | 0.397 |
| Ridge (alpha=10) | 19.19 | 17.59 | 0.501 | 21.82 | 0.582 |
| BiLSTM (2-layer) | 16.18 | 14.90 | 0.646 | 21.16 | 0.607 |
| **CNN-BiLSTM-Attention** | **15.58** | **14.08** | **0.685** | **21.89** | **0.580** |

### Results for Each Test Battery

The following table shows the performance of my main model on each of the six held-out test batteries:

| Battery | RMSE (Cycles) | MAE (Cycles) | R² |
|---|---:|---:|---:|
| B0005 | 14.78 | 13.85 | 0.771 |
| B0006 | 6.67 | 5.97 | 0.936 |
| B0007 | 38.62 | 35.56 | 0.149 |
| B0018 | 12.21 | 11.72 | 0.706 |
| B0033 | 13.15 | 10.01 | 0.765 |
| B0034 | 8.03 | 7.37 | 0.785 |

### Main Observations

- **More features improved the sequence models:** Adding electro-thermal charge/discharge indicators and EIS resistance ratios reduced the CNNBiLSTMAttention mean RMSE from 17.07 to 15.58 cycles. However, adding more features made the MLP perform worse, increasing its mean RMSE from 17.86 to 23.74 cycles. This suggests that the MLP struggled to handle the additional information.

- **Better predictions during capacity recovery:** For cycles with positive capacity recovery jumps (`delta_cap > +0.015 Ah`, n = 59), CNNBiLSTMAttention achieved an MAE of 11.64 cycles, compared to 17.92 cycles for Ridge regression. This is a 35% reduction in MAE. The convolutional and attention layers help the model recognize sudden changes without relying too heavily on a single measurement.

- **Early battery life was more difficult to predict:** The biggest performance issue occurred when RUL was above 80 cycles, particularly for B0007. Its total lifespan was 160 cycles, longer than any other battery in the training folds, which ranged from 75 to 122 cycles. This difference made early-life predictions more difficult.
