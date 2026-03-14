from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from emg_hgr.shared import *


import matplotlib.pyplot as plt
import numpy as np
from nina_helper import *


def visualize_db1_raw(folder_path, subject, channels=[0, 1, 2], duration=10):
    """
    Visualize raw EMG data from NinaPro DB1.

    Args:
        folder_path (string): Path to the folder containing raw .mat files
        subject (int): 1-27, subject index to visualize
        channels (list): Channel indices to visualize (default: first 3 channels)
        duration (float): Duration in seconds
    """
    # Load data
    info_dict = db1_info()
    data = import_db1(folder_path, subject, rest_length_cap=2)

    emg = data['emg']  # EMG data
    rep = data['rep']  # repetition labels
    move = data['move']  # movement labels
    fs = info_dict['fs']  # DB1 sampling rate is 100 Hz

    n_samples = int(duration * fs)
    if n_samples > emg.shape[0]:
        n_samples = emg.shape[0]

    time = np.arange(n_samples) / fs

    colors = plt.cm.tab10(np.linspace(0, 1, len(channels)))  # use tab10 color map

    plt.figure(figsize=(12, 8))

    plt.subplot(2, 1, 1)
    for i, ch in enumerate(channels):
        plt.plot(time, emg[:n_samples, ch], color=colors[i], label=f'Channel {ch + 1}')
    plt.ylabel('EMG Signal (mV)')
    plt.title(f'Subject {subject} - Raw EMG Data')
    plt.grid(True)
    plt.legend(fontsize='small')

    # Plot movement labels
    plt.subplot(2, 1, 2)
    plt.plot(time, move[:n_samples], color='purple')
    plt.ylabel('Movement')
    plt.grid(True)

    plt.tight_layout()
    plt.show()

    # Print basic info
    print(f"Total samples: {emg.shape[0]}")
    print(f"Duration: {emg.shape[0] / fs:.2f} seconds")
    print(f"Number of channels: {emg.shape[1]}")
    print(f"Unique movements: {np.unique(move).size}")
    print(f"Unique repetitions: {np.unique(rep[rep > 0]).size}")


# Example usage
if __name__ == "__main__":
    subject = 3  # choose any subject in 1-27
    visualize_db1_raw(db1_path, subject, channels=[0,1,2,3,4,5,6,7,8,9], duration=10)
