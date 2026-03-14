from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
import numpy as np

# Data
group_labels = [' ', ' ']
categories = ['DB1', 'DB5'] * 2
stride15 = [96.56, 96.07, 91.86, 92.16]  # CNN accuracy
stride30 = [96.72, 97.07, 93.57, 93.26]  # CNN + LSTM accuracy

# Layout
x = np.arange(len(categories))
width = 0.35

fig, ax = plt.subplots(figsize=(10, 6))

# Bar chart
rects1 = ax.bar(x - width/2, stride15, width, label='1D-CNN', color='#D77559', capsize=5)
rects2 = ax.bar(x + width/2, stride30, width, label='TCN', color='#E3C578', capsize=5)

# Add value labels
def add_labels(rects, values):
    for rect, val in zip(rects, values):
        height = rect.get_height()
        ax.annotate(f'{val:.2f}%',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=10)

add_labels(rects1, stride15)
add_labels(rects2, stride30)

# X-axis labels
ax.set_ylabel('Accuracy (%)')
ax.set_ylim(0, 110)
ax.set_xticks(x)
ax.set_xticklabels(categories)

# Add bottom group labels
group_centers = [0.5, 2.5]
for i, label in enumerate(group_labels):
    ax.text(group_centers[i], -12, label, ha='center', va='top', fontsize=12, fontweight='bold')

# Styling
ax.legend()
ax.grid(axis='y', linestyle='--', alpha=0.6)

# Make bottom labels visible
plt.subplots_adjust(bottom=0.2)
plt.tight_layout()
plt.show()
