import numpy as np
import pandas as pd
import os
from sklearn.metrics import r2_score, mean_absolute_error

def redd_accuracy (y_true, y_pred):
    abs_errors = np.abs(y_pred - y_true)
    numerator = np.sum(abs_errors)
    denominator = 2 * np.sum(y_true)  # Corrected for 1D array
    accuracy = 1 - (numerator / denominator)
    return accuracy

def compute_metrics_from_csv(pred_csv, real_csv, results_dir=None):
    """
    Compute REDD accuracy, R2 score, and MAE for a pair of CSV files containing predictions and real values.
    Uses column indices and assigns appliance names by order.
    """
    appliance_names = ["Stove", "Water Heater", "Washing Machine", "Fridge"]
    pred = pd.read_csv(pred_csv, header=None)
    real = pd.read_csv(real_csv, header=None)
    n_cols = min(pred.shape[1], real.shape[1], len(appliance_names))
    metrics = {}
    for i in range(n_cols):
        y_pred = pred.iloc[:, i].values
        y_true = real.iloc[:, i].values
        name = appliance_names[i]
        metrics[name] = {
            'redd_accuracy': redd_accuracy(y_true, y_pred),
            'r2_score': r2_score(y_true, y_pred),
            'mae': mean_absolute_error(y_true, y_pred)
        }
    # Save or print results
    if results_dir:
        os.makedirs(results_dir, exist_ok=True)
        base_name = os.path.splitext(os.path.basename(pred_csv))[0]
        result_file = os.path.join(results_dir, f"metrics_{base_name}.txt")
        with open(result_file, 'w') as f:
            for name, vals in metrics.items():
                f.write(f"{name}:\n")
                for k, v in vals.items():
                    f.write(f"  {k}: {v}\n")
        print(f"Metrics saved to {result_file}")
    else:
        for name, vals in metrics.items():
            print(f"{name}:")
            for k, v in vals.items():
                print(f"  {k}: {v}")
    return metrics
