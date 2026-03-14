from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from emg_hgr.shared import *


import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from nina_helper import *  # Includes db1_info, import_db1, normalise_emg, etc.
from emg_hgr.process_utils import *  # Assumes filter_data and notch_filter

# Global variables
info_dict = db1_info()
num_of_subject = 27


def visualize_db1_windows(folder_path, subject, window_len=150, window_stride=30, channels=[0, 1, 2]):
    """
    Visualize windowed segments from NinaPro DB1 and overlay multiple windows in one figure.

    Args:
        folder_path (string): Path to the folder containing raw .mat files
        subject (int): 1-27, subject index to visualize
        window_len (int): Window length
        window_stride (int): Window stride
        channels (list): Channel indices to visualize
    """
    # Load data
    data_dict = import_db1(folder_path, subject, rest_length_cap=2)
    emg_data = data_dict['emg']
    rep = data_dict['rep']
    move = data_dict['move']
    fs = info_dict['fs']  # DB1 sampling rate is 100 Hz

    # Convert emg_data to pandas DataFrame
    emg_data = pd.DataFrame(emg_data)

    # Signal processing
    emg_filtered = filter_data(data=emg_data, f=45, butterworth_order=4, btype='lowpass', fs=fs)
    emg_notched = notch_filter(data=emg_filtered, f0=50, Q=30, fs=fs)
    emg_filtered = emg_filtered.to_numpy()
    emg_notched = emg_notched.to_numpy()
    emg_normalised = normalise_emg(emg_notched, rep, rep)

    # Generate windows
    x_all, y_all, r_all = get_windows(info_dict['rep_labels'], window_len, window_stride, emg_normalised, move, rep,
                                      which_moves=desired_moves, get_valid_windows=True)

    # Ensure NumPy arrays
    x_all = np.asarray(x_all)

    # Visualize windows
    plt.figure(figsize=(12, 6))

    for i in range(min(5, len(x_all))):
        for ch in channels:
            plt.plot(x_all[i, :, ch], label=f'Window {i + 1} - Channel {ch + 1}')

    plt.title(f'Subject {subject} - Windowed EMG Segments')
    plt.xlabel('Sample Index within Window')
    plt.ylabel('Normalised Amplitude')
    plt.grid(True)
    plt.legend(fontsize='x-small')
    plt.tight_layout()
    plt.show()


# Example usage
if __name__ == "__main__":
    folder_path = db1_path  # your data path
    subject = 3  # choose any subject in 1-27
    visualize_db1_windows(folder_path, subject, window_len=150, window_stride=30, channels=[0, 1, 2, 3])
