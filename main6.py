import os
os.environ['TF_XLA_FLAGS'] = '--tf_xla_enable_xla_devices=false'
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers
try:
    tf.conf
except Exception:
    pass
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt

# ===================== CONFIGURATION ===================== #
data_files = [
    #'csv files/house9_mod.csv',
    'csv files/house2_mod.csv',
    'csv files/house14_mod.csv',
    'csv files/house15_mod.csv',
    'csv files/house20_mod.csv',
    #'csv files/house10_mod.csv',
    'csv files/house18_mod.csv',
    'csv files/house12_mod.csv',
    'csv files/house9_mod.csv',
]

columns = ['agg', 'st', 'wh', 'wm', 'fridge']
days_to_keep = 28
downsample_factor = 5*60           # e.g., aggregate 1s -> 60s
seconds_per_day = 86400 // downsample_factor
rows_to_keep = days_to_keep * seconds_per_day
sequence_length = 128
batch_size = 64
seed = 42
np.random.seed(seed)
tf.random.set_seed(seed)

# ===================== HELPERS / DATA UTILITIES ===================== #
def downsample_df(df, factor):
    n = len(df) // factor
    if n == 0:
        return df.copy()
    return df.iloc[:n * factor].groupby(np.arange(n * factor) // factor).mean().reset_index(drop=True)

def shuffle_days_across_houses(dfs, day_length=86400):
    # dfs: list of dataframes where rows are time steps
    all_days = []
    for df in dfs:
        num_days = len(df) // day_length
        all_days.extend([df.iloc[i * day_length:(i + 1) * day_length].reset_index(drop=True) for i in range(num_days)])
    perm = np.random.permutation(len(all_days))
    shuffled_days = [all_days[i] for i in perm]
    new_dfs = [pd.DataFrame(columns=dfs[0].columns) for _ in dfs]
    for i, day in enumerate(shuffled_days):
        house_idx = i % len(dfs)
        new_dfs[house_idx] = pd.concat([new_dfs[house_idx], day], ignore_index=True)
    return new_dfs

def create_sequences(X, y, seq_length):
    X_seq, y_seq = [], []
    for i in range(len(X) - seq_length + 1):
        X_seq.append(X[i:i + seq_length])
        y_seq.append(y[i:i + seq_length])
    return np.array(X_seq, dtype=np.float32), np.array(y_seq, dtype=np.float32)

def revert_sequences(sequences, seq_length):
    # sequences: (num_windows, seq_len, features)
    num_samples, _, num_features = sequences.shape
    original_length = num_samples + seq_length - 1
    reconstructed = np.zeros((original_length, num_features), dtype=np.float32)
    counts = np.zeros((original_length, 1), dtype=np.float32)
    for i in range(num_samples):
        reconstructed[i:i + seq_length] += sequences[i]
        counts[i:i + seq_length] += 1
    return reconstructed / (counts + 1e-8)

def make_window_dataset(X, y, seq_length, batch_size, shuffle=True):
    # Build sequence pairs for both inputs and targets so shapes match model output
    X_seq, y_seq = create_sequences(X, y, seq_length)
    ds = tf.data.Dataset.from_tensor_slices((X_seq, y_seq))
    if shuffle:
        ds = ds.shuffle(buffer_size=10000, seed=seed)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


# ===================== TRANSFORMER COMPONENTS ===================== #
class PositionalEmbedding(layers.Layer):
    def __init__(self, sequence_length, embed_dim):
        super(PositionalEmbedding, self).__init__()
        self.pos_emb = layers.Embedding(input_dim=sequence_length, output_dim=embed_dim)
        self.sequence_length = sequence_length
        self.embed_dim = embed_dim

    def call(self, x):
        # x: (batch, seq, embed)
        seq_len = tf.shape(x)[1]
        positions = tf.range(start=0, limit=seq_len, delta=1)
        pos_embeddings = self.pos_emb(positions)  # (seq, embed)
        return x + pos_embeddings

class TransformerBlock(layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, rate=0.1):
        super(TransformerBlock, self).__init__()
        self.att = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim // num_heads)
        self.ffn = tf.keras.Sequential([
            layers.Dense(ff_dim, activation="relu"),
            layers.Dense(embed_dim),
        ])
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6)
        self.dropout1 = layers.Dropout(rate)
        self.dropout2 = layers.Dropout(rate)

    def call(self, inputs, training=False, mask=None):
        attn_output = self.att(inputs, inputs, use_causal_mask=True)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(inputs + attn_output)
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        return self.layernorm2(out1 + ffn_output)

# ===================== LOAD, DOWNSAMPLE, NORMALIZE ===================== #
raw_dfs = [pd.read_csv(f).head(days_to_keep * 86400).reindex(columns=columns).astype('float32') for f in data_files]
raw_dfs = [downsample_df(df, downsample_factor) for df in raw_dfs]

# Fit scaler on training houses (all except last)
train_concat = pd.concat(raw_dfs[:-1], ignore_index=True)
scaler = StandardScaler()
scaler.fit(train_concat.astype('float32'))

# Normalize with scaler (avoid leaking test house)
df_list = [pd.DataFrame(scaler.transform(df), columns=df.columns) for df in raw_dfs]

# Shuffle only training houses by day
df_list[:-1] = shuffle_days_across_houses(df_list[:-1], seconds_per_day)

# Concatenate for global training dataset (train houses stacked)
data = pd.concat(df_list, ignore_index=True).to_numpy(dtype='float32')
X_all, y_all = data[:, :1], data[:, 1:]  # agg -> X, appliances -> y

# Prepare train / val / test splits
total_train_rows = (len(df_list) - 1) * rows_to_keep
train_indices = np.arange(0, total_train_rows, dtype=int)
test_house = df_list[-1].to_numpy()
start = 10 * seconds_per_day
end = 20 * seconds_per_day
start = max(0, start)
end = min(len(test_house), end)
X_test_raw = test_house[start:end, :1]
y_test_raw = test_house[start:end, 1:]
# Save X_test_raw (aggregate input for test set)
agg_mean = scaler.mean_[0]
agg_scale = scaler.scale_[0]
X_test_unscaled = X_test_raw * agg_scale + agg_mean
np.savetxt('results/x_test_transformer_house9_5min.csv', X_test_unscaled, delimiter=',')

X_train_raw, y_train_raw = X_all[train_indices], y_all[train_indices]
val_size = int(len(X_train_raw) * 0.1)
X_val_raw, y_val_raw = X_train_raw[-val_size:], y_train_raw[-val_size:]
X_train_raw, y_train_raw = X_train_raw[:-val_size], y_train_raw[:-val_size]

# Create tf datasets (replace the previous timeseries_dataset_from_array usage)
train_ds = make_window_dataset(X_train_raw, y_train_raw, sequence_length, batch_size, shuffle=True)
val_ds = make_window_dataset(X_val_raw, y_val_raw, sequence_length, batch_size, shuffle=False)
X_test, y_test = create_sequences(X_test_raw, y_test_raw, sequence_length)
test_ds = tf.data.Dataset.from_tensor_slices((X_test, y_test)).batch(batch_size)

# ===================== BUILD MODEL ===================== #
embed_dim = 128
num_heads = 8
ff_dim = 256
target_shape = y_all.shape[1]

inputs = layers.Input(shape=(sequence_length, 1))
x = layers.Conv1D(filters=embed_dim, kernel_size=5, padding="same", activation="relu")(inputs)
x = layers.Dense(embed_dim)(x)  # ensure projection
x = PositionalEmbedding(sequence_length, embed_dim)(x)
x = TransformerBlock(embed_dim, num_heads, ff_dim)(x)
x = TransformerBlock(embed_dim, num_heads, ff_dim)(x)
x = TransformerBlock(embed_dim, num_heads, ff_dim)(x)
x = layers.Dropout(0.2)(x)
outputs = layers.TimeDistributed(layers.Dense(target_shape, activation='linear'))(x)

model = tf.keras.Model(inputs=inputs, outputs=outputs)

opt = tf.keras.optimizers.Adam(learning_rate=1e-3, clipnorm=1.0)
model.compile(optimizer=opt, loss=tf.keras.losses.Huber(), metrics=['mae'], run_eagerly=True)

# ===================== CALLBACKS & TRAIN ===================== #
callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6),
    tf.keras.callbacks.ModelCheckpoint('files/transformer_nilm.keras', save_best_only=True)
]

model.fit(train_ds, validation_data=val_ds, epochs=3, callbacks=callbacks)

# ===================== EVALUATION / INVERSE SCALE ===================== #
y_pred = model.predict(test_ds)  # (num_windows, seq_len, target_shape)
y_test_recon = revert_sequences(y_test, sequence_length)
y_pred_recon = revert_sequences(y_pred, sequence_length)

# Inverse scale only appliance columns
appliance_indices = [1, 2, 3, 4]  # relative to original columns
mean = scaler.mean_[appliance_indices]
scale = scaler.scale_[appliance_indices]
# y_test_recon and y_pred_recon have shape (time, num_appliances)
y_test_unscaled = y_test_recon * scale + mean
y_pred_unscaled = y_pred_recon * scale + mean

print("R² Score:", r2_score(y_test_unscaled, y_pred_unscaled))

# Optional plotting and saving
for i in range(target_shape):
    plt.figure(figsize=(10, 3))
    plt.plot(y_test_unscaled[:2000, i], label='Actual')
    plt.plot(y_pred_unscaled[:2000, i], label='Predicted', alpha=0.7)
    plt.title(f"Appliance {i + 1} Disaggregation")
    plt.legend()
    plt.show()

os.makedirs('csv files', exist_ok=True)
np.savetxt('results/prediction_transformer_house9_5min.csv', y_pred_unscaled, delimiter=',')
np.savetxt('results/real_values_transformer_house9_5min.csv', y_test_unscaled, delimiter=',')
