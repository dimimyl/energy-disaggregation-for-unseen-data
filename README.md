# ⚡ Energy Disaggregation for Domestic Appliances

This repository implements deep learning-based energy disaggregation for domestic appliances using aggregate apparent power and device-level power measurements sampled every 1 second. The models are designed to generalize to unseen houses, enabling robust appliance-level energy monitoring from aggregate signals.

## 🚀 Project Overview

* **Goal:** Disaggregate aggregate power consumption into individual appliance usage for houses not seen during training.
* **Data:** CSV files with columns: aggregate power (`agg`) and device powers (`st`, `wh`, `wm`, `fridge`).
* **Sampling:** 1-second intervals.
* **Test Data:** To run the code, download the test data from the provided Google Drive link (to be added here).

## 🧠 Main Scripts and Architectures

### `main.py` — Baseline LSTM Model

* **Purpose:** Trains a standard LSTM-based sequence-to-sequence model for energy disaggregation.
* **Key Feature:** Uses LSTM layers to model temporal dependencies in aggregate and appliance signals.

### `main2.py` — Self-Supervised Masked Reconstruction

* **Purpose:** Implements contrastive/self-supervised learning (SSL) with masked reconstruction.
* **Key Feature:** Randomly masks elements in the input and trains the model to reconstruct them, improving feature learning and generalization.
* **Architecture:** LSTM-based, with SSL pretraining and fine-tuning phases.

### `main3.py` — Forecasting with Encoder-Decoder

* **Purpose:** Trains an encoder-decoder model for forecasting future appliance usage from past aggregate data.
* **Key Feature:** Uses a bidirectional LSTM encoder and LSTM decoder for sequence-to-sequence forecasting.
* **Architecture:** Combines SSL pretraining with forecasting.

### `main4.py` — Generalizable Model Training

* **Purpose:** Trains a model to generalize across multiple houses, saving the best model and global scaler.
* **Key Feature:** Focuses on transferability to unseen houses, using a global normalization strategy. Uses `tf.data.Dataset` for efficient data pipeline and batching.
* **Architecture:** LSTM-based, with careful train/validation/test splits to avoid data leakage.

### `main5.py` — Data Augmentation and Robustness

* **Purpose:** Explores data augmentation and robustness strategies for disaggregation.
* **Key Feature:** Shuffles days across houses and applies additional preprocessing to improve generalization.
* **Architecture:** LSTM-based, with robust training and evaluation routines.

### `main6.py` — Transformer-Based Disaggregation

* **Purpose:** Implements a transformer-based model as an alternative to LSTM for sequence modeling.
* **Key Feature:** Uses multi-head self-attention and positional embeddings to capture long-range dependencies in aggregate power signals. Designed to generalize to unknown house data.
* **Architecture:** Deep transformer encoder with convolutional input projection.

## 📊 Prediction and Evaluation

### `forward_prop.py`

* **Purpose:** Applies a pretrained Keras model (from `main4.py`) and a global scaler to new house data for inference.
* **Key Feature:** Demonstrates model generalization to unseen houses. Normalizes input, runs inference, inverts scaling, saves predictions and ground truth, and computes R² score.
* **Usage:**

  ```bash
  python forward_prop.py --csv "csv files/house15_mod_new.csv" --model files/best_model_generalizable.keras --scaler files/global_minmax_scaler.json
  ```

  Adjust arguments for other houses, models, or scalers as needed.

### `compute_metrics.py` — Metrics Aggregation and Summary Table

- **Purpose:** Computes evaluation metrics (REDD Accuracy, R² Score, and MAE) for all prediction and ground-truth CSV pairs stored in the `results/` directory.

- **Key Features:**
  - Automatically scans the `results/` folder for matching files:
    - `prediction_transformer_house*.csv`
    - `real_values_transformer_house*.csv`
  - Matches prediction and real-value files by house number.
  - Uses `compute_metrics_from_csv()` from `utils.py` to compute appliance-level metrics.
  - Computes:
    - **REDD Accuracy**
    - **R² Score**
    - **Mean Absolute Error (MAE)**
  - Adds a **Total** row per house (mean across all appliances).
  - Handles invalid metrics (negative REDD or R²) by marking them as `"LA"` (Low Accuracy).
  - Generates a structured summary table for reporting.

- **Output:**
  - Saves results as:
    ```
    results/metrics_summary.csv
    ```
  - Columns:
    - `House #`
    - `Appliance`
    - `REDD Accuracy`
    - `R2 Score`
    - `MAE`

- **Usage:**
  ```bash
  python compute_metrics.py --results_dir results

## 🛠 Utility and Plotting Scripts

* **`helper_functions.py`**: Sequence creation, wavelet transforms, and signal reconstruction utilities.
* **`utils.py`**: Metric computation (REDD accuracy, R², MAE), CSV metric evaluation, and summary table generation.
* **`plot_results_from_csv.py`**: Plots aggregate and appliance-level predictions vs. ground truth, with normalization inversion and scientific formatting.
* **`plot_energy_consumption.py`**: Visualizes device energy consumption as pie charts, including aggregate and "other" device categories, and handles DC offset removal.
* **`plot_utils.py`**: Common plotting functions for result visualization.
* **`load_model.py`**: Loads a trained model and scaler, applies to test data, and plots results.
* **`wavelet_transform.py`**: Implements wavelet-based feature extraction for advanced signal processing.

## 📁 Directory Structure

* `csv files/` — Input and output CSVs for training, validation, and test sets.
* `files/` — Saved models, scalers, and configuration files.
* `results/` — Prediction and evaluation outputs, including summary tables.
* `weights/` — Pretrained model weights (if any).

## ▶️ How to Run

1. **Prepare Data:** Download and place the required CSV files in the `csv files/` directory (Google Drive link: https://drive.google.com/drive/folders/1K8sNmgXp7FOB3isw0KJ1AbtQcUm-oY9Y?usp=sharing).
2. **Train a Model:** Run one of the `main*.py` scripts to train a model (see above for architecture differences).
3. **Inference:** Use `forward_prop.py` or `load_model.py` to apply a trained model to new house data.
4. **Evaluation:** Use `utils.py` and plotting scripts to compute metrics and visualize results.

## 📝 Notes

* Each `main*.py` script implements a different deep learning architecture or training strategy for energy disaggregation.
* The code is modular and can be extended for additional appliances or architectures.
* For best results, use the global scaler and model produced by `main4.py` for inference on unseen houses.

---
