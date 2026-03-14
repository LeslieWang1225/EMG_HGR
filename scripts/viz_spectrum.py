from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from nina_helper import *  # Includes db1_info, import_db1, normalise_emg, etc.
from scipy.fft import fft, fftfreq  # FFT utilities
from emg_hgr.shared import *

# Global variables
info_dict = db5_info()
num_of_subject = 27


def visualize_db1_processed(folder_path, subject, channel=0, start_time=0, end_time=10):
    """
    Visualize time-domain and frequency-domain plots of raw EMG for NinaPro DB1 (single channel).

    Args:
        folder_path (string): Path to the folder containing raw .mat files
        subject (int): 1-27, subject index to visualize
        channel (int): Channel index to visualize (default: 0)
        start_time (float): Start time in seconds
        end_time (float): End time in seconds (default: 10)
    """
    # Load data
    data_dict = import_db5(folder_path, subject, rest_length_cap=2)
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

    # Create time axis
    time = np.arange(start_sample, end_sample) / fs

    # Convert emg_data to pandas DataFrame
    emg_data = pd.DataFrame(emg_data)

    # Plot time domain
    plt.figure(figsize=(12, 6))

    plt.subplot(2, 1, 1)
    plt.plot(time, emg_data.iloc[start_sample:end_sample, channel], color='blue', label=f'Channel {channel + 1}')
    plt.xlabel('Time (s)')
    plt.ylabel('Amplitude (mV)')
    plt.title(f'Raw EMG Signal - Channel {channel + 1} (Time: {start_time}s to {end_time}s)')
    plt.grid(True)
    plt.legend(fontsize='small')

    # Plot frequency domain
    N = end_sample - start_sample
    freq = fftfreq(N, 1 / fs)
    freq = freq[:N // 2]

    signal = emg_data.iloc[start_sample:end_sample, channel].to_numpy()
    fft_result = fft(signal)
    fft_amplitude = np.abs(fft_result)[:N // 2]

    plt.subplot(2, 1, 2)
    plt.plot(freq, fft_amplitude, color='blue', label=f'Channel {channel + 1}')
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Amplitude (mV)')
    plt.title(f'Spectrum of Raw EMG - Channel {channel + 1}')
    plt.grid(True)
    plt.legend(fontsize='small')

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
    print(
        f"Unique repetitions in segment: {np.unique(rep[start_sample:end_sample][rep[start_sample:end_sample] > 0]).size}")


# Example usage
if __name__ == "__main__":
    folder_path = db5_path  # your data path
    subject = 3  # choose any subject in 1-27
    visualize_db1_processed(folder_path, subject, channel=4, start_time=300, end_time=1000)
