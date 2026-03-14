from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy.signal import butter, filtfilt
from scipy.fft import fft, fftfreq
from nina_helper import *  # Includes db5_info, import_db5, etc.
from emg_hgr.process_utils import *  # Assumes filter_data
from emg_hgr.shared import *


# Bandpass filter function
def bandpass_filter(data, lowcut, highcut, fs, order=4):
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist
    b, a = butter(order, [low, high], btype='band')
    filtered_data = filtfilt(b, a, data, axis=0)
    return filtered_data


def visualize_db5_signal_processing(folder_path, subject, channel=0, start_time=0, end_time=10):
    """
    Visualize raw, filtered, and smoothed time-domain signals and frequency-domain spectra
    for NinaPro DB5 (single channel).

    Args:
        folder_path (string): Path to the folder containing raw .mat files
        subject (int): 1-10, subject index to visualize
        channel (int): Channel index to visualize (default: 0)
        start_time (float): Start time in seconds
        end_time (float): End time in seconds (default: 10)
    """
    # Load data
    info_dict = db5_info()
    data_dict = import_db5(folder_path, subject, rest_length_cap=2)
    emg_data = data_dict['emg']
    fs = info_dict['fs']  # DB5 sampling rate is 200 Hz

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

    # Apply bandpass filter
    emg_filtered = bandpass_filter(emg_data.values, lowcut=5, highcut=90, fs=fs)

    # Rectify and smooth
    emg_recified = np.abs(emg_filtered)
    emg_smoothed = pd.DataFrame(emg_recified).rolling(window=10, min_periods=1).mean().values

    # Plot time-domain signals
    plt.figure(figsize=(12, 10))

    # Raw signal
    plt.subplot(3, 1, 1)
    plt.plot(time, emg_data.iloc[start_sample:end_sample, channel], label='Raw Signal')
    plt.title('Raw EMG Signal')
    plt.xlabel('Time (s)')
    plt.ylabel('Amplitude')
    plt.grid(True)

    # Filtered signal
    plt.subplot(3, 1, 2)
    plt.plot(time, emg_filtered[start_sample:end_sample, channel], label='Filtered Signal')
    plt.title('Bandpass Filtered EMG Signal (5-90 Hz)')
    plt.xlabel('Time (s)')
    plt.ylabel('Amplitude')
    plt.grid(True)

    # Smoothed signal
    plt.subplot(3, 1, 3)
    plt.plot(time, emg_smoothed[start_sample:end_sample, channel], label='Smoothed Signal')
    plt.title('Smoothed EMG Signal')
    plt.xlabel('Time (s)')
    plt.ylabel('Amplitude')
    plt.grid(True)

    plt.tight_layout()
    plt.show()

    # Plot frequency-domain signals
    N = end_sample - start_sample
    freqs = fftfreq(N, 1 / fs)[:N // 2]

    raw_signal = emg_data.iloc[start_sample:end_sample, channel].values
    filtered_signal = emg_filtered[start_sample:end_sample, channel]
    smoothed_signal = emg_smoothed[start_sample:end_sample, channel]

    raw_fft = np.abs(fft(raw_signal))[:N // 2]
    filtered_fft = np.abs(fft(filtered_signal))[:N // 2]
    smoothed_fft = np.abs(fft(smoothed_signal))[:N // 2]

    plt.figure(figsize=(12, 8))

    plt.subplot(3, 1, 1)
    plt.plot(freqs, raw_fft, label='Raw Signal Spectrum')
    plt.title('Raw Signal Spectrum')
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Amplitude')
    plt.grid(True)

    plt.subplot(3, 1, 2)
    plt.plot(freqs, filtered_fft, label='Filtered Signal Spectrum')
    plt.title('Filtered Signal Spectrum')
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Amplitude')
    plt.grid(True)

    plt.subplot(3, 1, 3)
    plt.plot(freqs, smoothed_fft, label='Smoothed Signal Spectrum')
    plt.title('Smoothed Signal Spectrum')
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Amplitude')
    plt.grid(True)

    plt.tight_layout()
    plt.show()


# Example usage
if __name__ == "__main__":
    folder_path = db5_path  # your data path
    subject = 1
    visualize_db5_signal_processing(folder_path, subject, channel=0, start_time=100, end_time=120)
