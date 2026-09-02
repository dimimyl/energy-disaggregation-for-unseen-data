from tensorflow import keras
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.metrics import r2_score
from plot_utils import plot_results
import json

# ===================== SEQUENCE HELPERS ===================== #
def create_sequences(X, y, seq_length):
    X_seq, y_seq = [], []
    for i in range(len(X) - seq_length):
        X_seq.append(X[i:i + seq_length])
        y_seq.append(y[i:i + seq_length])
    return np.array(X_seq, dtype=np.float32), np.array(y_seq, dtype=np.float32)

def revert_sequences(sequences, seq_length):
    num_samples, _, num_features = sequences.shape
    original_length = num_samples + seq_length - 1

    reconstructed = np.zeros((original_length, num_features), dtype=np.float32)
    counts = np.zeros((original_length, 1), dtype=np.float32)

    for i in range(num_samples):
        reconstructed[i:i + seq_length] += sequences[i]
        counts[i:i + seq_length] += 1

    reconstructed /= counts
    return reconstructed

def invert_minmax(data, min_vals, max_vals):
    return data * (max_vals - min_vals + 1e-8) + min_vals

# ===================== CONFIG ===================== #
columns = ['agg', 'st', 'wh', 'wm', 'fridge']
appliance_cols = ['st', 'wh', 'wm', 'fridge']

seconds_per_day = 86400
test_start = 10 * seconds_per_day
test_end   = 20 * seconds_per_day

batch_size = 128
sequence_length = 128

# ===================== LOAD & NORMALIZE ===================== #
test_file = 'csv files/house10_mod.csv'
test_df = pd.read_csv(test_file)[columns].iloc[test_start:test_end]

with open('files/global_minmax_scaler.json', 'r') as f:
    scaler = json.load(f)

#min_vals_all = test_df.min()
#max_vals_all = test_df.max()

#print(min_vals_all)
#print(max_vals_all)

min_vals_all = np.array([scaler["min"][col] for col in columns])
max_vals_all = np.array([scaler["max"][col] for col in columns])

test_data = ((test_df - min_vals_all) / (max_vals_all - min_vals_all + 1e-8)).to_numpy(dtype=np.float32)

X = test_data[:, :1]    # agg
y = test_data[:, 1:]    # appliances

X_test, y_test = create_sequences(X, y, sequence_length)

test_ds = (
    tf.data.Dataset
    .from_tensor_slices((X_test, y_test))
    .batch(batch_size)
    .prefetch(tf.data.AUTOTUNE)
)

# ===================== LOAD MODEL ===================== #
model = keras.models.load_model("files/best_model_12.keras")

# ===================== EVALUATION ===================== #
eval_loss, eval_mae = model.evaluate(test_ds, verbose=1)
print(f"Evaluation Loss: {eval_loss:.4f}, MAE: {eval_mae:.4f}")

# ===================== PREDICTION ===================== #
y_pred = model.predict(test_ds)

# ===================== RECONSTRUCT & R² ===================== #
y_test_reconstructed = revert_sequences(y_test, sequence_length)
y_pred_reconstructed = revert_sequences(y_pred, sequence_length)

# ===================== INVERT NORMALIZATION ===================== #
#min_vals = min_vals_all[appliance_cols].to_numpy(dtype=np.float32)
#max_vals = max_vals_all[appliance_cols].to_numpy(dtype=np.float32)

min_vals = np.array([scaler["min"][col] for col in appliance_cols])
max_vals = np.array([scaler["max"][col] for col in appliance_cols])

y_pred_inv = invert_minmax(y_pred_reconstructed, min_vals, max_vals)
y_test_inv = invert_minmax(y_test_reconstructed, min_vals, max_vals)

# ===================== SAVE NORMALIZED RESULTS ===================== #
np.savetxt('csv files/predictions_forward.csv', y_pred_reconstructed, delimiter=',')
np.savetxt('csv files/real_values_forward.csv', y_test_reconstructed, delimiter=',')

# ===================== PLOT ===================== #
plot_results(y_test_inv, y_pred_inv)

