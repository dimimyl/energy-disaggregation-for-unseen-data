import numpy as np
import json
import matplotlib.pyplot as plt


# ========== INVERSE MIN-MAX FUNCTION ==========
def invert_minmax(data, min_vals, max_vals):
    return data * (max_vals - min_vals + 1e-8) + min_vals


# ========== LOAD DATA ==========
y_pred_raw = np.genfromtxt('csv files/predictions_12.csv', delimiter=',')
y_test_raw = np.genfromtxt('csv files/real_values_12.csv', delimiter=',')

# ========== LOAD SCALERS ==========
with open("files/global_minmax_scaler.json", "r") as json_file:
    scalers = json.load(json_file)

appliance_cols = ['st', 'wh', 'wm', 'fridge']
appliance_names = ['Stove', 'Water Heater', 'Washing Machine', 'Fridge']

min_vals = np.array([scalers["min"][col] for col in appliance_cols])
max_vals = np.array([scalers["max"][col] for col in appliance_cols])

# ========== SCALE INVERSION ==========
y_pred = invert_minmax(y_pred_raw, min_vals, max_vals)
y_test = invert_minmax(y_test_raw, min_vals, max_vals)

# ===================== SCIENTIFIC PLOTTING ===================== #
# Use 'default' or 'classic' if seaborn styles are not installed
plt.style.use('seaborn-v0_8-muted')

fig, axes = plt.subplots(4, 1, figsize=(12, 14), sharex=True)

# Generate the full time axis based on the data length
time_axis = np.arange(y_test.shape[0])

for i, ax in enumerate(axes):
    ax.plot(time_axis, y_test[:, i], label='Ground Truth', color='black', lw=1.0)
    ax.plot(time_axis, y_pred[:, i], label='Prediction', color='red', lw=0.8, alpha=0.7)

    ax.set_title(appliance_names[i], fontsize=16, fontweight='bold')
    ax.set_ylabel('Apparent Power (VA)', fontsize=14)
    ax.grid(True, linestyle=':', alpha=0.5)
    ax.set_ylim(bottom=0)
    ax.tick_params(axis='x', labelsize=16)  # Maximize x-axis tick font
    ax.tick_params(axis='y', labelsize=16)  # Optional: y-axis ticks

axes[0].legend(loc='upper right', ncol=2, frameon=True, fontsize=14)
axes[-1].set_xlabel('Time (sec)', fontsize=16)

plt.tight_layout()
plt.savefig('disaggregation_full_results.png', dpi=300)
plt.show()