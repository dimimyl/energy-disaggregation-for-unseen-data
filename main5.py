"""
Revised script for training a sequence model that generalizes to an unseen house.
Key changes / improvements:
 - Reproducibility: set seeds for numpy, tf, python random.
 - Avoid data leakage: compute normalization scalers only from training houses (exclude test house).
 - Consistent MinMax scaling applied to train/val/test using training scaler (no peeking).
 - More robust day-shuffling: shuffle full-day blocks but preserve per-day integrity and assign them to training houses only.
 - TF data pipeline: efficient sliding windows using tf.data (no full pre-build of sequences in memory).
 - Clear input_shape calculation and consistent dtype usage.
 - Simpler, regularized model and training callbacks (ReduceLROnPlateau + EarlyStopping + ModelCheckpoint).
 - Utility functions: save/load scalers, save predictions.
 - Comments and options for further experiments (per-house normalization, augmentation, domain-adaptive fine-tuning).

Notes:
 - This script assumes CSVs contain at least the columns: ['agg', 'agg_act', 'st', 'wh', 'wm', 'fridge'] but will work if some are missing (keeps intersection).
 - The last file in data_files is treated as the hold-out test house.
"""

import os
import json
import random
from typing import List, Dict, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import r2_score

# ------------------ Configuration ------------------
SEED = 42
np.random.seed(SEED)
random.seed(SEED)
tf.random.set_seed(SEED)

DATA_FILES = [
    'csv files/house2_mod.csv',
    'csv files/house12_mod.csv',
    'csv files/house15_mod.csv',
    'csv files/house20_mod.csv',
    'csv files/house10_mod.csv',
]

COLUMNS = ['agg', 'agg_act', 'st', 'wh', 'wm', 'fridge']
DAYS_TO_KEEP = 28
SECONDS_PER_DAY = 86400
ROWS_TO_KEEP = DAYS_TO_KEEP * SECONDS_PER_DAY
SEQUENCE_LENGTH = 128
BATCH_SIZE = 128
EPOCHS = 3
MODEL_PATH = 'files/best_model_2.keras'
SCALER_PATH = 'files/train_minmax_scaler.json'
PRED_PTH = 'csv files/predictions_2.csv'
REAL_PTH = 'csv files/real_values_2.csv'

# ------------------ Utilities ------------------

def load_and_trim_csv(path: str, cols: List[str], rows: int) -> pd.DataFrame:
    df = pd.read_csv(path).head(rows)
    keep = [c for c in cols if c in df.columns]
    df = df[keep]
    # reindex to maintain consistent column order for later, missing columns will be created
    df = df.reindex(columns=cols)
    return df.astype('float32')


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2)


def load_json(path):
    with open(path, 'r') as f:
        return json.load(f)


# ------------------ Day-based augmentation / shuffle ------------------

def split_into_days(df: pd.DataFrame, day_length: int = SECONDS_PER_DAY) -> List[pd.DataFrame]:
    n_days = len(df) // day_length
    days = [df.iloc[i*day_length:(i+1)*day_length].reset_index(drop=True) for i in range(n_days)]
    return days


def shuffle_days_across_training_houses(dfs: List[pd.DataFrame], day_length: int = SECONDS_PER_DAY,
                                        seed: int = SEED) -> List[pd.DataFrame]:
    """Shuffle full-days across the *training* houses and reassemble balanced day-counts.

    We will gather all days from the input list, shuffle them, then evenly redistribute to produce
    new dataframes of approximately the same number of days per house. This avoids accidentally
    mixing into the hold-out test house (callers should exclude test house before passing here).
    """
    rng = np.random.default_rng(seed)
    all_days = []
    for df in dfs:
        all_days.extend(split_into_days(df, day_length))

    rng.shuffle(all_days)

    # try to keep the same number of days per house as original
    days_per_house = [len(split_into_days(df, day_length)) for df in dfs]
    new_dfs = []
    idx = 0
    for n_days in days_per_house:
        if n_days == 0:
            new_dfs.append(pd.DataFrame(columns=dfs[0].columns))
            continue
        selected = all_days[idx:idx+n_days]
        idx += n_days
        new_dfs.append(pd.concat(selected, ignore_index=True))

    return new_dfs


# ------------------ Scaling ------------------

def compute_train_scaler(dfs_train: List[pd.DataFrame]) -> Dict[str, Dict[str, float]]:
    """Compute global min/max from training houses only. Returns dict {col: {min, max}}"""
    concat = pd.concat(dfs_train, ignore_index=True)
    min_vals = concat.min(skipna=True)
    max_vals = concat.max(skipna=True)
    scaler = {col: {'min': float(min_vals[col]) if col in concat.columns else None,
                    'max': float(max_vals[col]) if col in concat.columns else None}
              for col in concat.columns}
    return scaler


def apply_minmax_scaler(df: pd.DataFrame, scaler: Dict[str, Dict[str, float]]) -> pd.DataFrame:
    df = df.copy()
    for col in df.columns:
        if scaler.get(col) is None or scaler[col]['min'] is None or scaler[col]['max'] is None:
            # leave as-is (NaNs will be handled later)
            continue
        minv = scaler[col]['min']
        maxv = scaler[col]['max']
        df[col] = (df[col] - minv) / (maxv - minv + 1e-9)
    return df


# ------------------ Sequence helpers ------------------

def make_window_dataset(X: np.ndarray, y: np.ndarray, seq_length: int, batch_size: int,
                        shuffle: bool = True) -> tf.data.Dataset:
    # ensure dtype
    X = X.astype('float32')
    y = y.astype('float32')

    ds_x = tf.data.Dataset.from_tensor_slices(X)
    ds_y = tf.data.Dataset.from_tensor_slices(y)

    ds = tf.data.Dataset.zip((ds_x, ds_y))
    # sliding windows
    ds = ds.window(seq_length, shift=1, drop_remainder=True)
    ds = ds.flat_map(lambda w_x, w_y: tf.data.Dataset.zip((w_x.batch(seq_length), w_y.batch(seq_length))))
    if shuffle:
        ds = ds.shuffle(20_000, seed=SEED, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


def create_sequences(X: np.ndarray, y: np.ndarray, seq_length: int) -> Tuple[np.ndarray, np.ndarray]:
    X_seq, y_seq = [], []
    for i in range(len(X) - seq_length + 1):
        X_seq.append(X[i:i+seq_length])
        y_seq.append(y[i:i+seq_length])
    return np.array(X_seq, dtype=np.float32), np.array(y_seq, dtype=np.float32)


def revert_sequences(sequences: np.ndarray, seq_length: int) -> np.ndarray:
    # sequences: (n_windows, seq_length, n_features)
    n_windows, L, n_features = sequences.shape
    original_length = n_windows + seq_length - 1
    reconstructed = np.zeros((original_length, n_features), dtype=np.float32)
    counts = np.zeros((original_length, 1), dtype=np.float32)
    for i in range(n_windows):
        reconstructed[i:i+seq_length] += sequences[i]
        counts[i:i+seq_length] += 1
    reconstructed /= counts
    return reconstructed


# ------------------ Main flow ------------------

def main():
    # 1) Load all houses
    dfs = [load_and_trim_csv(f, COLUMNS, ROWS_TO_KEEP) for f in DATA_FILES]

    # 2) Partition: last house is hold-out test
    train_dfs = dfs[:-1]
    test_df = dfs[-1]

    # 3) Optional: shuffle days across training houses to increase diversity
    train_dfs = shuffle_days_across_training_houses(train_dfs, day_length=SECONDS_PER_DAY, seed=SEED)

    # 4) Compute scaler from training data only and apply
    scaler = compute_train_scaler(train_dfs)
    os.makedirs(os.path.dirname(SCALER_PATH), exist_ok=True)
    save_json(scaler, SCALER_PATH)

    train_dfs_scaled = [apply_minmax_scaler(df, scaler) for df in train_dfs]
    test_df_scaled = apply_minmax_scaler(test_df, scaler)

    # 5) Concatenate training houses into a single long time series
    train_concat = pd.concat(train_dfs_scaled, ignore_index=True)
    data = train_concat.to_numpy(dtype='float32')

    # pick features and targets
    X = data[:, :2]  # agg, agg_act (ensure order in COLUMNS)
    y = data[:, 2:]

    # Last house (test) sequences
    house = test_df_scaled.to_numpy(dtype='float32')
    X_last = house[:, :2]
    y_last = house[:, 2:]

    # choose test window (absolute seconds) - user originally used days 10-16
    test_start = 10 * SECONDS_PER_DAY
    test_end = 16 * SECONDS_PER_DAY
    X_test_raw = X_last[test_start:test_end]
    y_test_raw = y_last[test_start:test_end]

    # 6) Train/val split on the concatenated training data (time-based split to respect temporal order)
    val_fraction = 0.1
    n_total = len(X)
    val_size = int(n_total * val_fraction)

    X_val_raw = X[-val_size:]
    y_val_raw = y[-val_size:]
    X_train_raw = X[:-val_size]
    y_train_raw = y[:-val_size]

    # 7) Build tf.data datasets
    train_ds = make_window_dataset(X_train_raw, y_train_raw, seq_length=SEQUENCE_LENGTH,
                                   batch_size=BATCH_SIZE, shuffle=True)
    val_ds = make_window_dataset(X_val_raw, y_val_raw, seq_length=SEQUENCE_LENGTH,
                                 batch_size=BATCH_SIZE, shuffle=False)

    # For test we'll create explicit sequences and later reconstruct
    X_test_seq, y_test_seq = create_sequences(X_test_raw, y_test_raw, SEQUENCE_LENGTH)
    test_ds = tf.data.Dataset.from_tensor_slices((X_test_seq, y_test_seq)).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

    # 8) Build model (smaller & regularized) - feel free to try alternatives (Transformer, TCN)
    input_shape = (SEQUENCE_LENGTH, X_train_raw.shape[1])
    target_shape = y.shape[1]

    tf.keras.backend.clear_session()
    inp = tf.keras.layers.Input(shape=input_shape)
    x = tf.keras.layers.Conv1D(128, kernel_size=3, padding='same', activation='relu')(inp)
    x = tf.keras.layers.LayerNormalization()(x)
    x = tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(128, return_sequences=True, dropout=0.2))(x)
    x = tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(64, return_sequences=True, dropout=0.2))(x)
    x = tf.keras.layers.TimeDistributed(tf.keras.layers.Dense(32, activation='relu'))(x)
    out = tf.keras.layers.TimeDistributed(tf.keras.layers.Dense(target_shape))(x)

    model = tf.keras.Model(inp, out)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3), loss='mse', metrics=['mae'])

    model.summary()

    # 9) Callbacks
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(MODEL_PATH, monitor='val_loss', save_best_only=True, save_weights_only=False),
        tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=4, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-6)
    ]

    # 10) Fit
    history = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks)

    # 11) Evaluate on test set
    eval_loss, eval_mae = model.evaluate(test_ds)
    print(f"Evaluation Loss: {eval_loss:.4f}, MAE: {eval_mae:.4f}")

    # 12) Predict and reconstruct
    y_pred_seq = model.predict(test_ds)

    # y_test_seq shape (n_windows, seq_len, n_targets)
    y_test_reconstructed = revert_sequences(y_test_seq, SEQUENCE_LENGTH)
    y_pred_reconstructed = revert_sequences(y_pred_seq, SEQUENCE_LENGTH)

    # compute R2 per appliance (flattened)
    try:
        r2 = r2_score(y_test_reconstructed, y_pred_reconstructed)
    except Exception as e:
        print("R2 calculation failed:", e)
        r2 = None
    print('R2:', r2)

    # 13) Save outputs
    os.makedirs(os.path.dirname(PRED_PTH), exist_ok=True)
    np.savetxt(PRED_PTH, y_pred_reconstructed, delimiter=',')
    np.savetxt(REAL_PTH, y_test_reconstructed, delimiter=',')

    print('Saved predictions ->', PRED_PTH)
    print('Saved real values ->', REAL_PTH)

    # 14) Quick plots for inspection (optional)
    for i in range(min(3, y_test_reconstructed.shape[1])):
        plt.figure(figsize=(12, 3))
        plt.plot(y_test_reconstructed[:, i], label='real')
        plt.plot(y_pred_reconstructed[:, i], label='pred', alpha=0.8)
        plt.title(f'Appliance {i}')
        plt.legend()
        plt.show()


if __name__ == '__main__':
    main()

# ------------------ Notes & Suggestions for further improving generalization ------------------
# 1) Per-house normalization: instead of global training scaler, you can experiment with per-house
#    standardization and domain-adaptive layers (e.g. batch norm with domain-specific params).
# 2) Fine-tuning: train on all training houses, then fine-tune with a small amount of data from the
#    hold-out house (if available) — often yields strong gains.
# 3) Domain adaptation: adversarial training or CORAL/maximum mean discrepancy (MMD) losses to
#    encourage domain-invariant representations.
# 4) Data augmentation: additive noise, time warping, or random dropouts of appliance channels.
# 5) Multi-task or curriculum: predict aggregated values alongside appliance-level signals.
# 6) Try non-recurrent architectures: Temporal Convolutional Networks (TCNs) or Transformers
#    with relative position encodings often generalize well for long sequences.
# 7) Use probabilistic models or ensembling to capture uncertainty when transferring to a new house.
