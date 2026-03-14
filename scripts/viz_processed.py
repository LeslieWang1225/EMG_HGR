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
from emg_hgr.process_utils import *  # Assumes filter_data and notch_filter are included

# Global variables
info_dict = db1_info()
num_of_subject = 27

def visualize_db1_processed(folder_path, subject, channels=[0, 1, 2], start_time=0, end_time=10):
    """
    Visualize raw and processed EMG for a specific time window in NinaPro DB1.

    Args:
        folder_path (string): Path to the folder containing raw .mat files
        subject (int): 1-27, subject index to visualize
        channels (list): Channel indices to visualize (default: first 3 channels)
        start_time (float): Start time in seconds
        end_time (float): End time in seconds (default: 10)
    """
    # Load data
    data_dict = import_db1(folder_path, subject, rest_length_cap=2)
    reps = info_dict['rep_labels']
    nb_test_reps = 3
    nb_splits = 12
    train_reps, test_reps = gen_split_rand(reps, nb_test_reps, nb_splits, base=[2, 5, 7])

    emg_data = data_dict['emg']  # EMG data
    rep = data_dict['rep']  # repetition labels
    move = data_dict['move']  # movement labels
    fs = info_dict['fs']  # DB1 sampling rate is 100 Hz

    # Compute sample range for the time window
    start_sample = int(start_time * fs)
    end_sample = int(end_time * fs)

    # Ensure sample range is within data length
    if start_sample < 0:
        start_sample = 0
    if end_sample > emg_data.shape[0]:
        end_sample = emg_data.shape[0]
    if start_sample >= end_sample:
        raise ValueError("start_time must be less than end_time and within data duration")

    # Create time axis (absolute time)
    time = np.arange(start_sample, end_sample) / fs

    # Convert emg_data to pandas DataFrame
    emg_data = pd.DataFrame(emg_data)

    # Signal processing
    emg_filtered = filter_data(data=emg_data, f=45, butterworth_order=4, btype='lowpass', fs=fs)
    emg_notched = notch_filter(data=emg_filtered, f0=50, Q=30, fs=fs)
    emg_filtered = emg_filtered.to_numpy()  # convert to numpy array
    emg_notched = emg_notched.to_numpy()  # ensure numpy array
    emg_normalised = normalise_emg(emg_notched, rep, train_reps[0, :])

    # Define colors
    colors = plt.cm.tab10(np.linspace(0, 1, len(channels)))

    # Create figure
    plt.figure(figsize=(12, 10))

    # Subplot 1: raw EMG
    plt.subplot(4, 1, 1)
    for i, ch in enumerate(channels):
        plt.plot(time, emg_data.iloc[start_sample:end_sample, ch], color=colors[i], label=f'Channel {ch + 1}')
    plt.xlabel('Time (s)')
    plt.ylabel('Amplitude (mV)')
    plt.title(f'Subject {subject} - EMG Signal Processing Stages (Time: {start_time}s to {end_time}s)')
    plt.grid(True)
    plt.legend(fontsize='x-small')

    # Subplot 2: low-pass filtered
    plt.subplot(4, 1, 2)
    for i, ch in enumerate(channels):
        plt.plot(time, emg_filtered[start_sample:end_sample, ch], color=colors[i], label=f'Channel {ch + 1}')
    plt.xlabel('Time (s)')
    plt.ylabel('Amplitude (mV)')
    plt.title('Low-pass Filtered (45Hz)')
    plt.grid(True)
    plt.legend(fontsize='x-small')

    # Subplot 3: notch filtered
    plt.subplot(4, 1, 3)
    for i, ch in enumerate(channels):
        plt.plot(time, emg_notched[start_sample:end_sample, ch], color=colors[i], label=f'Channel {ch + 1}')
    plt.xlabel('Time (s)')
    plt.ylabel('Amplitude (mV)')
    plt.title('Notch Filtered (50Hz)')
    plt.grid(True)
    plt.legend(fontsize='x-small')

    # Subplot 4: normalized + movement labels
    plt.subplot(4, 1, 4)
    for i, ch in enumerate(channels):
        plt.plot(time, emg_normalised[start_sample:end_sample, ch], color=colors[i], label=f'Channel {ch + 1}')
    move_scaled = move[start_sample:end_sample] / max(move[start_sample:end_sample]) * max(
        emg_normalised[start_sample:end_sample].flatten())
    plt.plot(time, move_scaled, color='purple', alpha=0.5, label='Movement (scaled)')
    plt.xlabel('Time (s)')
    plt.ylabel('Normalised Amplitude')
    plt.title('Normalised + Movement')
    plt.grid(True)
    plt.legend(fontsize='x-small')

    plt.tight_layout()
    plt.show()

    # Print basic info
    total_duration = emg_data.shape[0] / fs
    print(f"Total samples: {emg_data.shape[0]}")
    print(f"Total duration: {total_duration:.2f} seconds")
    print(f"Displayed samples: {end_sample - start_sample}")
    print(f"Displayed duration: {(end_sample - start_sample) / fs:.2f} seconds")
    print(f"Number of channels: {emg_data.shape[1]}")
    print(f"Unique movements in segment: {np.unique(move[start_sample:end_sample]).size}")
    print(f"Unique repetitions in segment: {np.unique(rep[start_sample:end_sample][rep[start_sample:end_sample] > 0]).size}")


# Example usage
if __name__ == "__main__":
    folder_path = db1_path  # your data path
    subject = 3  # choose any subject in 1-27
    channels = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]  # show all 10 channels
    visualize_db1_processed(folder_path, subject, channels=channels, start_time=50, end_time=70)
