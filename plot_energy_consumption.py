import pandas as pd
import matplotlib.pyplot as plt

# File paths
pred_file = 'results/prediction_transformer_house10_10min.csv'
real_file = 'results/real_values_transformer_house10_10min.csv'
agg_file = 'results/x_test_transformer_house10_10min.csv'

devices = ['Stove', 'Water Heater', 'Washing Machine', 'Fridge']

# Read CSVs
pred_df = pd.read_csv(pred_file, header=None)
real_df = pd.read_csv(real_file, header=None)
agg = pd.read_csv(agg_file, header=None).squeeze()


pred_df.columns = devices
real_df.columns = devices

# Compute total energy (sum over time for each device)
pred_energy = pred_df.sum()
real_energy = real_df.sum()

# Subtract DC offset (minimum value) from aggregate before computing percentages
agg_dc = agg.min()
print(f"Computed DC offset (min of aggregate): {agg_dc:.2f}")
agg_adj = agg # - agg_dc # Shift aggregate up to remove negative offset
agg_energy = agg_adj.sum()

# Compute percentages based on adjusted aggregate
pred_percent = 100 * pred_energy / agg_energy
real_percent = 100 * real_energy / agg_energy
print(real_percent)
print(pred_percent)

# Add 'Other Devices' category for remaining percentage
pred_other = 100 - pred_percent.sum()
real_other = 100 - real_percent.sum()

labels = pred_energy.index.tolist() + ['Other Devices']
pred_values = list(pred_percent.values) + [pred_other]
real_values = list(real_percent.values) + [real_other]

fig, axs = plt.subplots(1, 2, figsize=(12, 6))

# Prediction pie chart
wedges1, texts1, autotexts1 = axs[0].pie(pred_values, labels=labels, autopct='%1.1f%%', startangle=90, textprops={'fontsize': 14})
axs[0].set_title('Predicted Energy Consumption (%)', fontsize=16)
axs[0].legend(wedges1, labels, title="Devices", loc="upper center",
              bbox_to_anchor=(0.5, -0.05), ncol=2, fontsize=11, title_fontsize=12)

# Real values pie chart
wedges2, texts2, autotexts2 = axs[1].pie(real_values, labels=labels, autopct='%1.1f%%', startangle=90, textprops={'fontsize': 14})
axs[1].set_title('Real Energy Consumption (%)', fontsize=16)
axs[1].legend(wedges2, labels, title="Devices", loc="upper center",
              bbox_to_anchor=(0.5, -0.05), ncol=2, fontsize=11, title_fontsize=12)

plt.tight_layout(rect=(0, 0.08, 1, 1))
plt.show()
