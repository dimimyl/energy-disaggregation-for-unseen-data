import argparse
import json
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import r2_score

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

# ===================== MAIN SCRIPT ===================== #
def main():
    parser = argparse.ArgumentParser(description='Forward propagate a pretrained model on a new house.')
    parser.add_argument('--csv', type=str, required=True, help='Path to new house CSV file')
    parser.add_argument('--model', type=str, default='files/best_model_11.keras', help='Path to pretrained Keras model')
    parser.add_argument('--scaler', type=str, default='files/global_minmax_scaler.json', help='Path to global scaler JSON')
    parser.add_argument('--seq_length', type=int, default=128, help='Sequence length')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size')
    parser.add_argument('--output_pred', type=str, default='csv files/predictions_forward.csv', help='Output predictions CSV')
    parser.add_argument('--output_true', type=str, default='csv files/real_values_forward.csv', help='Output ground truth CSV')
    args = parser.parse_args()

    columns = ['agg', 'st', 'wh', 'wm', 'fridge']
    appliance_cols = ['st', 'wh', 'wm', 'fridge']

    # Load scaler
    with open(args.scaler, 'r') as f:
        scaler = json.load(f)
    min_vals = np.array([scaler['min'][col] for col in columns], dtype=np.float32)
    max_vals = np.array([scaler['max'][col] for col in columns], dtype=np.float32)
    min_vals_appl = np.array([scaler['min'][col] for col in appliance_cols], dtype=np.float32)
    max_vals_appl = np.array([scaler['max'][col] for col in appliance_cols], dtype=np.float32)

    # Load data
    df = pd.read_csv(args.csv)[columns]
    data = ((df - min_vals) / (max_vals - min_vals + 1e-8)).to_numpy(dtype=np.float32)
    X = data[:, :1]  # agg
    y = data[:, 1:]  # appliances

    X_seq, y_seq = create_sequences(X, y, args.seq_length)
    ds = (
        tf.data.Dataset
        .from_tensor_slices((X_seq, y_seq))
        .batch(args.batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )

    # Load model
    model = keras.models.load_model(args.model)

    # Predict
    y_pred = model.predict(ds)

    # Revert sequences
    y_true_recon = revert_sequences(y_seq, args.seq_length)
    y_pred_recon = revert_sequences(y_pred, args.seq_length)

    # Save normalized results
    np.savetxt(args.output_pred, y_pred_recon, delimiter=',')
    np.savetxt(args.output_true, y_true_recon, delimiter=',')

    # Invert normalization
    y_pred_inv = invert_minmax(y_pred_recon, min_vals_appl, max_vals_appl)
    y_true_inv = invert_minmax(y_true_recon, min_vals_appl, max_vals_appl)

    # R2 score
    r2 = r2_score(y_true_inv, y_pred_inv)
    print('R² Score:', r2)

    # Optionally plot (if plot_utils is available)
    try:
        from plot_utils import plot_results
        plot_results(y_true_inv, y_pred_inv)
    except ImportError:
        print('plot_utils not found, skipping plot.')

if __name__ == '__main__':
    main()
