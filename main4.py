import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import json
import tensorflow as tf
from sklearn.metrics import r2_score
from utils import redd_accuracy
from sklearn.metrics import mean_absolute_error

# ===================== CONFIGURATION ===================== #
data_files = [
    'csv files/house2_mod.csv',
    'csv files/house14_mod.csv',
    'csv files/house15_mod.csv',
    'csv files/house20_mod.csv',
    'csv files/house9_mod.csv',
    'csv files/house12_mod.csv',
    'csv files/house18_mod.csv',
    'csv files/house21_mod.csv',
]

columns = ['agg', 'st', 'wh', 'wm', 'fridge']
days_to_keep = 25
seconds_per_day = 86400
rows_to_keep = days_to_keep * seconds_per_day
sequence_length = 128 # LSTM sequence length
batch_size = 128

# ===================== FUNCTIONS ===================== #
def shuffle_days_across_houses(dfs, day_length=86400):
    """
    Shuffle full-day blocks across multiple houses.
    """
    all_days = []
    day_house_map = []

    # Extract days from all houses
    for house_idx, df in enumerate(dfs):
        num_days = len(df) // day_length
        days = [df.iloc[i*day_length:(i+1)*day_length] for i in range(num_days)]
        all_days.extend(days)
        day_house_map.extend([house_idx] * num_days)

    # Shuffle the days globally
    perm = np.random.permutation(len(all_days))
    shuffled_days = [all_days[i] for i in perm]
    shuffled_house_map = np.random.choice(range(len(dfs)), size=len(shuffled_days))

    # Recombine into new DataFrames for each house
    new_dfs = [pd.DataFrame(columns=dfs[0].columns) for _ in dfs]
    for day, house_idx in zip(shuffled_days, shuffled_house_map):
        new_dfs[house_idx] = pd.concat([new_dfs[house_idx], day], ignore_index=True)

    return new_dfs

def plot_house(df, house_name):
    plt.figure(figsize=(14, 5))
    for col in df.columns:
        plt.plot(df[col], label=col, linewidth=0.8)
    plt.title(f"House: {house_name}")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Normalized Power")
    plt.legend()
    plt.tight_layout()
    plt.show()

def create_sequences(X, y, seq_length):
    X_seq, y_seq = [], []
    for i in range(len(X) - seq_length):
        X_seq.append(X[i:i+seq_length])
        y_seq.append(y[i:i+seq_length])
    return np.array(X_seq, dtype=np.float32), np.array(y_seq, dtype=np.float32)

def revert_sequences(sequences, seq_length):
    num_samples, _, num_features = sequences.shape
    original_length = num_samples + seq_length - 1
    reconstructed = np.zeros((original_length, num_features), dtype=np.float32)
    counts = np.zeros((original_length, 1), dtype=np.float32)
    for i in range(num_samples):
        reconstructed[i:i+seq_length] += sequences[i]
        counts[i:i+seq_length] += 1
    reconstructed /= counts
    return reconstructed

def make_window_dataset(X, y, seq_length, batch_size, shuffle=True):
    """
    Build a tf.data pipeline that yields (batch, seq_len, features) without
    pre-building all sequences in memory.
    """
    # Ensure float32
    X = X.astype('float32')
    y = y.astype('float32')

    ds = tf.data.Dataset.from_tensor_slices((X, y))
    # Create sliding windows over time
    ds = ds.window(seq_length, shift=1, drop_remainder=True)

    # window_x and window_y are themselves Datasets; we batch them into
    # (seq_len, feat) tensors
    ds = ds.flat_map(
        lambda window_x, window_y: tf.data.Dataset.zip((
            window_x.batch(seq_length),
            window_y.batch(seq_length)
        ))
    )

    if shuffle:
        ds = ds.shuffle(10000, reshuffle_each_iteration=True)

    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds

# ===================== LOAD RAW DATA (NO NORMALIZATION) ===================== #
raw_dfs = []

for f in data_files:
    df = pd.read_csv(f).head(rows_to_keep)

    # add agg_diff
    #df['agg_diff'] = df['agg'].diff().fillna(0)

    df = df.reindex(columns=columns)
    raw_dfs.append(df.astype('float32'))

# ===================== GLOBAL NORMALIZATION (TRAIN HOUSES ONLY) ===================== #
train_raw_dfs = raw_dfs[:-1]  # exclude test house
train_concat = pd.concat(train_raw_dfs, ignore_index=True)

global_min = train_concat.min()
global_max = train_concat.max()

global_scaler = {
    "min": global_min.to_dict(),
    "max": global_max.to_dict()
}

# save scaler
with open("files/global_minmax_scaler.json", "w") as f:
    json.dump(global_scaler, f)

# ===================== APPLY GLOBAL NORMALIZATION ===================== #
df_list = []
for df in raw_dfs:
    df_norm = (df - global_min) / (global_max - global_min + 1e-8)
    df_list.append(df_norm.astype('float32'))

# ===================== PLOT EACH HOUSE BEFORE SHUFFLING ===================== #
#for df, name in zip(df_list, data_files):
#    plot_house(df, name)

# ===================== SHUFFLE DAYS ACROSS TRAINING HOUSES ===================== #
# Exclude last house for testing
df_list[:-1] = shuffle_days_across_houses(df_list[:-1], seconds_per_day)

# ===================== PLOT EACH HOUSE AFTER SHUFFLING ===================== #
#for df, name in zip(df_list[:-1], data_files[:-1]):
#    plot_house(df, name + " (after shuffle)")

# ===================== COMBINE DATA ===================== #
data = pd.concat(df_list, ignore_index=True).to_numpy(dtype='float32')
X = data[:, :1]  # agg, agg_act
y = data[:, 1:]  # appliances

# ===================== SPLITTING ===================== #
house_segments = [(i * rows_to_keep, (i + 1) * rows_to_keep) for i in range(len(df_list))]

train_indices = np.concatenate(
    [np.arange(*house_segments[i]) for i in range(len(df_list) - 1)]
)

house = df_list[-1].to_numpy(dtype='float32')
X_last = house[:, :1]
y_last = house[:, 1:]

test_start = 10 * seconds_per_day
test_end   = 20 * seconds_per_day

X_train_raw, y_train_raw = X[train_indices], y[train_indices]
X_test_raw = X_last[test_start:test_end]
y_test_raw = y_last[test_start:test_end]

# ===================== TRAIN / VAL SPLIT ON RAW DATA ===================== #
val_fraction = 0.1
val_size = int(len(X_train_raw) * val_fraction)

X_val_raw  = X_train_raw[-val_size:]
y_val_raw  = y_train_raw[-val_size:]
X_train_raw = X_train_raw[:-val_size]
y_train_raw = y_train_raw[:-val_size]

# ===================== BUILD DATASETS (TF.DATA) ===================== #
train_ds = make_window_dataset(
    X_train_raw, y_train_raw,
    seq_length=sequence_length,
    batch_size=batch_size,
    shuffle=True
)

val_ds = make_window_dataset(
    X_val_raw, y_val_raw,
    seq_length=sequence_length,
    batch_size=batch_size,
    shuffle=False
)

# For test, we still build sequences explicitly (smaller size)
X_test, y_test = create_sequences(X_test_raw, y_test_raw, sequence_length)

test_ds = tf.data.Dataset.from_tensor_slices((X_test, y_test))
test_ds = test_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

y_test_reconstructed = revert_sequences(y_test, sequence_length)

print(y_test_reconstructed.shape)
for i in range(y_test_reconstructed.shape[1]):
    plt.plot(y_test_reconstructed[:, i])
    plt.show()

input_shape = (sequence_length, X.shape[1 - 0*0])  # or simply (sequence_length, X_train_raw.shape[1])
target_shape = y.shape[1]

# ===================== MODEL ===================== #
model = tf.keras.models.Sequential([
    tf.keras.layers.Conv1D(filters=128, kernel_size=3, activation='relu',
                           padding='same', input_shape=input_shape),
    tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(128, return_sequences=True)),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.LSTM(64, return_sequences=True),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.LSTM(32, return_sequences=True),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(64, return_sequences=True)),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.TimeDistributed(tf.keras.layers.Dense(target_shape, activation='relu'))
])

model.compile(optimizer='adam', loss='mse', metrics=['mae'])

early_stop = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss', patience=3, restore_best_weights=True
)

checkpoint = tf.keras.callbacks.ModelCheckpoint(
    filepath="files/best_model_12.keras",
    monitor="val_loss",
    save_best_only=True,
    save_weights_only=False
)

model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=3,
    callbacks=[early_stop, checkpoint]
)

# ===================== EVALUATION ===================== #
eval_loss, eval_mae = model.evaluate(test_ds)
print(f"Evaluation Loss: {eval_loss:.4f}, MAE: {eval_mae:.4f}")

# predict on test_ds -> stacked 3D array matching y_test
y_pred = model.predict(test_ds)

# ===================== RECONSTRUCT & R² ===================== #
y_test_reconstructed = revert_sequences(y_test, sequence_length)
y_pred_reconstructed = revert_sequences(y_pred, sequence_length)

accuracy = r2_score(y_test_reconstructed, y_pred_reconstructed)
print("R² Score Accuracy:", accuracy)
redd_accuracy = redd_accuracy(y_test_reconstructed, y_pred_reconstructed)
print(" REDD Accuracy:", redd_accuracy)
mae= mean_absolute_error(y_test_reconstructed, y_pred_reconstructed)
print(" MAE:", mae)

# Store metrics in a dictionary
metrics = {
    "r2_score": float(accuracy),
    "redd_accuracy": float(redd_accuracy),
    "mae": float(mae)
}

# Save to JSON file
with open("files/metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

print("Metrics saved to metrics.json")

# ===================== SAVE RESULTS ===================== #
np.savetxt('csv files/predictions_12.csv', y_pred_reconstructed, delimiter=',')
np.savetxt('csv files/real_values_12.csv', y_test_reconstructed, delimiter=',')
# Save X_test_raw (aggregate input for test set)
np.savetxt('csv files/x_test_12.csv', X_test_raw, delimiter=',')
