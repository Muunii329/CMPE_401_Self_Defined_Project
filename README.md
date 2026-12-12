# Lithium-Ion Battery Remaining Useful Life (RUL) Prediction

CMPE 401 Self-Defined Project

# Project Objective

Lithium-ion batteries do not lose their capacity at a constant rate. As they go through repeated charge and discharge cycles, their internal resistance increases and some active lithium is lost. However, resting between tests can sometimes cause a temporary recovery in measured capacity.

This project focuses on predicting the Remaining Useful Life (RUL) of lithium-ion batteries. RUL is defined as the number of discharge cycles remaining before a battery reaches a sustained end-of-life (EOL) capacity of 1.42 Ah. This represents roughly 30% capacity loss from the rated capacity of 2.0 Ah.

The project uses historical NASA PCoE battery cycling data stored in `.mat` files. The main goal is to predict RUL using past measurements without using any information from the battery being tested during training, data scaling, or early stopping.

## Dataset Audit and Curation

The `data/` folder contains 34 NASA battery files, from `B0005` to `B0056`. After reviewing the data, 28 files were excluded because they were not suitable for a consistent room-temperature RUL prediction model.

The main reasons for excluding these files were:

- `B0025` to `B0028` (28 cycles) and `B0029` to `B0032` (40 cycles) stopped testing early. Their capacities were still between 1.56 Ah and 1.77 Ah, which is above the EOL threshold.
- `B0036` stopped at 1.559 Ah (20% capacity loss) without reaching the 1.42 Ah threshold.
- `B0038` to `B0048` and `B0053` to `B0056` were tested at different temperatures (44°C or 4°C) or had their discharge current changed to 4A during testing. These changes caused sudden drops in measured capacity.
- `B0049` to `B0052` stopped early because of software problems. For example, `B0052` only had 4 valid discharge cycles, while `B0050` had empty `Capacity` arrays.

After removing these 28 files, six batteries remained. All six were tested at 24°C and 2A and completed their run-to-failure tests:

| Battery | Discharge Cycles |
|---|---:|
| B0005 | 122 |
| B0006 | 106 |
| B0007 | 160 |
| B0018 | 93 |
| B0033 | 109 |
| B0034 | 75 |
| **Total** | **665** |

These six batteries provide 665 discharge cycles and 575 sliding windows, each containing 16 consecutive cycles.

A complete record of the dataset inspection and exclusions is available in `results/dataset_audit.json`.

## Model Architecture and Deep Learning Concepts

The main model is called `CNNBiLSTMAttention`. It has 50,946 trainable parameters and combines three different deep learning methods to work with battery time-series data.

**1. 1D Convolutional Feature Extractor**

The model starts with two `Conv1d` layers, each using a kernel size of 3 and 32 channels. Batch Normalization, GELU activation functions, and dropout (0.3) are also used.

These layers help the model identify local patterns in battery degradation, such as changes in capacity over consecutive cycles.

**2. Two-Layer Bidirectional LSTM**

The next part is a two-layer Bidirectional LSTM with a hidden size of 32 in each direction.

Unlike a regular LSTM, a bidirectional LSTM processes the sequence in both forward and backward directions. This helps it recognize patterns across the entire 16-cycle window, including long-term capacity loss and short-term capacity recovery.

Layer Normalization is applied after the LSTM to help stabilize the model.

**3. Temporal Self-Attention**

The attention layer assigns a learned weight to each of the 16 time steps using softmax.

This allows the model to focus more on cycles that contain useful information instead of relying only on the final LSTM output.

**4. Training and Regularization**

Several techniques were used to make training more reliable and prevent data leakage.

- **Nested Leave-One-Battery-Out (LOBO) Cross-Validation:** Each experiment holds out one battery for testing. The remaining five batteries are used for training and validation. Five inner splits are created, with four batteries used for training and one for validation in each split. Data scaling parameters (`mean`, `std`) and early-stopping checkpoints are calculated using only the training and validation batteries. The held-out test battery is never used during these steps.
- **Huber Loss and Gradient Clipping:** `HuberLoss(delta=5.0)` is used to reduce the effect of sudden capacity changes. Gradient clipping with `max_norm=1.0` also prevents large gradients from destabilizing training.
- **AdamW and Cosine Annealing:** The model uses AdamW with a learning rate of `2e-3` and weight decay of `1e-3`. Cosine Annealing adjusts the learning rate during training. Each inner split is trained for 100 epochs with a batch size of 64.
- **Ensemble Prediction:** The five trained inner models are combined to produce the final prediction for each held-out battery.

## Bug Fixes Made to the Original Repository

Several problems were found in the original code and fixed before running the final experiments.

**1. Empty and Incorrect MATLAB Records (`dataset.py`)**

Some MATLAB files contained empty or incomplete records. For example, `B0050` had empty `Capacity` arrays.

Bounds checks and `NaN` checks were added to handle these cases safely. Early low-current conditioning cycles were also skipped.

Another issue was that different batteries started with different capacities and cutoff voltages. Their cutoff voltages ranged from 2.0V to 2.7V, while their initial capacities ranged from 1.65 Ah to 2.03 Ah.

Instead of using these raw values directly, the code now calculates health indicators relative to each battery's first three healthy cycles. This makes comparisons between batteries more consistent.

**2. Data Leakage During Training (`train.py`)**

The original `train.py` had a problem with test data leakage. It passed `val_names=[test_battery]` into `train_one_fold`, meaning the held-out test battery was also used to select the best model checkpoint.

This meant the model was indirectly using test information during training.

This was fixed by introducing Nested LOBO cross-validation. The test battery is now kept completely separate from training, validation, data scaling, and checkpoint selection.

**3. Evaluation and Reporting Improvements (`evaluate.py`)**

The original evaluation code was also missing several useful comparisons and analysis tools.

The following improvements were made:

- Fixed figure sizing for the generated plots.
- Added five baseline models: Physics Extrapolation, Ridge, MLP, 1D-CNN, and BiLSTM.
- Added three feature sets for comparison:
  - `minimal`: 4 features.
  - `electro_thermal`: 10 features.
  - `full`: 14 features.
- Added analysis of prediction errors at different stages of battery life.
- Added analysis of errors during sudden capacity recovery.
- Added checks for overfitting and underfitting.

## Repository Structure

The repository is organized into the following files and folders:

- `dataset.py`: Reads and checks the NASA `.mat` files, extracts 14 baseline-normalized features, and creates sliding-window datasets for PyTorch.
- `model.py`: Contains the main `CNNBiLSTMAttention` model, the `TemporalAttention` layer, and the alternative models used for comparison (`CNN1DRegressor`, `BiLSTMRegressor`, and `MLPRegressor`).
- `train.py`: Handles Nested LOBO training and saves the trained ensemble checkpoints in `checkpoints/`.
- `evaluate.py`: Loads the saved models, evaluates their performance, runs feature and architecture comparisons, analyzes prediction errors, and generates plots.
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

To inspect the keys available in the raw MATLAB files without starting training:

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

The following results show how the main model performed on each of the six held-out batteries:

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
- **Early battery life was more difficult to predict:** The largest performance issue occurred when RUL was above 80 cycles, particularly for B0007. Its total lifespan was 160 cycles, longer than any other battery in the training folds, which ranged from 75 to 122 cycles. This difference made early-life predictions more difficult.
