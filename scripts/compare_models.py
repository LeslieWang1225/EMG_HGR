from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
import numpy as np

# Data
models = ['Random Forest', 'CWT-CNN+LSTM', '1D-CNN', 'TCN', '1D-CNN+KAN', 'TCN+KAN']
datasets = ['DB1', 'DB5', 'DB1', 'DB5']

# Accuracy data for each dataset
data = {
    'DB1': [90.99, 94.13, 96.56, 96.72, 95.82, 96.91],
    'DB5': [89.23, 92.74, 96.07, 97.07, 96.18, 97.27],
    'DB1 ': [86.22, 88.66, 91.86, 93.57, 92.12, 93.74],
    'DB5 ': [87.62, 89.68, 92.16, 93.26, 92.34, 93.82]
}

colors = ['#66CDAA', '#4682B4', '#5A8FCE', '#8A2BE2','#4682B4',  '#4B0082']

# Bar chart setup
fig, ax = plt.subplots(figsize=(8, 6))
bar_width = 0.05
index = np.array([0, 0.35, 0.9, 1.25])

# Plot bars for each model
for i, model in enumerate(models):
    accuracies = [data[list(data.keys())[j]][i] for j in range(len(datasets))]
    ax.bar(index + i * bar_width, accuracies, bar_width, label=model, color=colors[i])

# Axis labels and title
ax.set_ylabel('Accuracy (%)', fontsize=12)
ax.set_xticks(index + bar_width * (len(models) - 1) / 2)
ax.set_xticklabels(['DB1', 'DB5', 'DB1', 'DB5'], fontsize=10)
ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize=10)

# Add a separator line to distinguish 5-gesture and 9-gesture sections
ax.axvline(x=0.75, color='gray', linestyle='--', linewidth=1)

# Style adjustments
ax.tick_params(axis='both', which='major', labelsize=10)
ax.grid(True, axis='y', linestyle='--', alpha=0.7)
ax.set_ylim(0, 100)

# Adjust layout
plt.tight_layout()

# Add space at the bottom via subplot adjustment
plt.subplots_adjust(bottom=0.11)

# Show plot
plt.show()
