import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import json
import tensorflow as tf
from sklearn.metrics import r2_score

# ===================== CONFIGURATION ===================== #
data_files = [
    'csv files/house2_mod.csv',
    'csv files/house14_mod.csv',
    'csv files/house15_mod.csv',
    'csv files/house20_mod.csv',
    'csv files/house9_mod.csv',
    'csv files/house18_mod.csv',
    'csv files/house10_mod.csv', # test house
]

columns = ['agg', 'agg_diff', 'st', 'wh', 'wm', 'fridge']
days_to_keep = 28
seconds_per_day = 86400
rows_to_keep = days_to_keep * seconds_per_day
sequence_length = 128
batch_size = 128

# ===================== FUNCTIONS ===================== #
def shuffle_days_across_houses(dfs, day_length=86400):
    all_days = []

    for df in dfs:
        num_days = len(df) // day_length
        for i in range(num_days):
            all_days.append(df.iloc[i*day_length:(i+1)*day_length])

    perm = np.random.permutation(len(all_days))
    all_days = [all_days[i] for i in perm]

    new_dfs = [pd.DataFrame(columns=dfs[0].columns) for _ in dfs]
    for i, day in enumerate(all_days):
        new_dfs[i % len(dfs)] = pd.concat([new_dfs[i % len(dfs)], day])

    return new_dfs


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

    return reconstructed / counts


def make_window_dataset(X, y, seq_length, batch_size, shuffle=True):
    X = X.astype('float32')
    y = y.astype('float32')

    ds = tf.data.Dataset.from_tensor_slices((X, y))
    ds = ds.window(seq_length, shift=1, drop_remainder=True)
    ds = ds.flat_map(
        lambda wx, wy: tf.data.Dataset.zip((
            wx.batch(seq_length),
            wy.batch(seq_length)
        ))
    )

    if shuffle:
        ds = ds.shuffle(10000, reshuffle_each_iteration=True)

    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

# ===================== LOAD RAW DATA (NO NORMALIZATION) ===================== #
raw_dfs = []

for f in data_files:
    df = pd.read_csv(f).head(rows_to_keep)

    # add agg_diff
    df['agg_diff'] = df['agg'].diff().fillna(0)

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

# ===================== COMBINE DATA ===================== #
data = pd.concat(df_list, ignore_index=True).to_numpy(dtype='float32')

X = data[:, :2]   # agg, agg_diff
y = data[:, 2:]   # appliances

# ===================== SPLITTING ===================== #
house_segments = [
    (i * rows_to_keep, (i + 1) * rows_to_keep)
    for i in range(len(df_list))
]

train_indices = np.concatenate(
    [np.arange(*house_segments[i]) for i in range(len(df_list) - 1)]
)

test_house = df_list[-1].to_numpy(dtype='float32')
X_last = test_house[:, :2]
y_last = test_house[:, 2:]

test_start = 10 * seconds_per_day
test_end = 20 * seconds_per_day

X_train_raw, y_train_raw = X[train_indices], y[train_indices]
X_test_raw = X_last[test_start:test_end]
y_test_raw = y_last[test_start:test_end]

# ===================== TRAIN / VAL SPLIT ===================== #
val_fraction = 0.2
val_size = int(len(X_train_raw) * val_fraction)

X_val_raw = X_train_raw[-val_size:]
y_val_raw = y_train_raw[-val_size:]
X_train_raw = X_train_raw[:-val_size]
y_train_raw = y_train_raw[:-val_size]

# ===================== DATASETS ===================== #
train_ds = make_window_dataset(
    X_train_raw, y_train_raw,
    sequence_length, batch_size, shuffle=True
)

val_ds = make_window_dataset(
    X_val_raw, y_val_raw,
    sequence_length, batch_size, shuffle=False
)

X_test, y_test = create_sequences(X_test_raw, y_test_raw, sequence_length)

test_ds = tf.data.Dataset.from_tensor_slices((X_test, y_test))
test_ds = test_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

# ===================== MODEL ===================== #
input_shape = (sequence_length, X.shape[1])
target_shape = y.shape[1]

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
    filepath="files/best_model_13.keras",
    monitor="val_loss",
    save_best_only=True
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

y_pred = model.predict(test_ds)

# ===================== RECONSTRUCT & R² ===================== #
y_test_reconstructed = revert_sequences(y_test, sequence_length)
y_pred_reconstructed = revert_sequences(y_pred, sequence_length)

r2 = r2_score(y_test_reconstructed, y_pred_reconstructed)
print("R² Score:", r2)

# ===================== SAVE RESULTS ===================== #
np.savetxt('csv files/predictions_13.csv', y_pred_reconstructed, delimiter=',')
np.savetxt('csv files/real_values_13.csv', y_test_reconstructed, delimiter=',')

