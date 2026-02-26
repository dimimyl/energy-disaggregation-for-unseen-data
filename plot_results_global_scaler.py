import numpy as np
import matplotlib.pyplot as plt

# ========== INVERSE MIN-MAX FUNCTION ==========
def invert_minmax(data, min_vals, max_vals):
    return data * (max_vals - min_vals + 1e-8) + min_vals

# ========== LOAD DATA ==========
y_pred = np.genfromtxt('csv files/predictions_forward.csv', delimiter=',')
y_test = np.genfromtxt('csv files/real_values_forward.csv', delimiter=',')

appliance_names = ['Stove', 'Water Heater', 'Washing Machine', 'Fridge']

plt.style.use('seaborn-v0_8-muted')
fig, axes = plt.subplots(4, 1, figsize=(12, 14), sharex=True)

time_axis = np.arange(y_test.shape[0])

for i, ax in enumerate(axes):
    ax.plot(time_axis, y_test[:, i], label='Ground Truth', color='black', lw=1.0)
    ax.plot(time_axis, y_pred[:, i], label='Transformer Prediction', color='red', lw=0.8, alpha=0.7)
    ax.set_title(appliance_names[i], fontsize=16, fontweight='bold')
    ax.set_ylabel('Apparent Power (VA)', fontsize=14)
    ax.grid(True, linestyle=':', alpha=0.5)
    ax.set_ylim(bottom=0)
    ax.tick_params(axis='x', labelsize=16)
    ax.tick_params(axis='y', labelsize=16)

axes[0].legend(loc='upper right', ncol=2, frameon=True, fontsize=14)
axes[-1].set_xlabel('Time (sec)', fontsize=16)

plt.tight_layout()
plt.savefig('disaggregation_full_results.png', dpi=300)
plt.show()
