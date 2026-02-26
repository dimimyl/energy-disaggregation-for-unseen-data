import numpy as np
import json
import matplotlib.pyplot as plt

# ========== LOAD DATA ==========
y_pred = np.genfromtxt('csv files/prediction_transformer_house12.csv', delimiter=',')
y_test = np.genfromtxt('csv files/real_values_transformer_house12.csv', delimiter=',')
x_test = np.genfromtxt('csv files/x_test_transformer_house12_more_houses.csv', delimiter=',')

# ========== LOAD SCALERS ==========
with open("files/global_minmax_scaler.json", "r") as json_file:
    scalers = json.load(json_file)

appliance_cols = ['agg', 'st', 'wh', 'wm', 'fridge']
appliance_names = ['Aggregate', 'Stove', 'Water Heater', 'Washing Machine', 'Fridge']

# ===================== SCIENTIFIC PLOTTING ===================== #
# Use 'default' or 'classic' if seaborn styles are not installed
plt.style.use('seaborn-v0_8-muted')

# Plot aggregate and all appliances (including aggregate)
fig, axes = plt.subplots(5, 1, figsize=(14, 24), sharex=True)  # Increased height for more space

# Generate the full time axis based on the data length
time_axis = np.arange(y_test.shape[0])

# Remove DC subtraction from aggregate (no DC removal here)
# Plot aggregate power
axes[0].plot(time_axis, x_test, label='Aggregate Power', color='blue', lw=1.2)
axes[0].set_ylabel('Power (VA)', fontsize=14)
axes[0].grid(True, linestyle=':', alpha=0.5)
axes[0].set_ylim(bottom=0)
axes[0].tick_params(axis='x', labelsize=16)
axes[0].tick_params(axis='y', labelsize=16)
axes[0].legend(loc='upper right', fontsize=14)
axes[0].text(0.01, 0.85, appliance_names[0], transform=axes[0].transAxes, fontsize=14,
             va='top', ha='left', bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'))

# Plot each device (st, wh, wm, fridge)
for i in range(4):
    ax = axes[i + 1]
    ax.plot(time_axis, y_test[:, i], label='Ground Truth', color='black', lw=1.2)
    ax.plot(time_axis, y_pred[:, i], label='Prediction', color='red', lw=1.0, alpha=0.7)
    ax.set_ylabel('Power (VA)', fontsize=14)
    ax.grid(True, linestyle=':', alpha=0.5)
    ax.set_ylim(bottom=0)
    ax.tick_params(axis='x', labelsize=16)
    ax.tick_params(axis='y', labelsize=16)
    ax.legend(loc='upper right', ncol=2, frameon=True, fontsize=14)
    # Place appliance name lower in the plot
    ax.text(0.01, 0.85, appliance_names[i + 1], transform=ax.transAxes, fontsize=16,
            va='top', ha='left', bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'))

# Always show x-axis label on the last plot and make sure x-ticks are visible
axes[-1].set_xlabel('Time (min)', fontsize=16)
for ax in axes:
    ax.xaxis.set_visible(True)
    ax.tick_params(axis='x', which='both', labelbottom=True)

plt.tight_layout(rect=[0, 0.03, 1, 0.98], h_pad=3.0)  # Add vertical padding between subplots
plt.show()