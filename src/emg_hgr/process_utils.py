import numpy as np

from emg_hgr.shared import *
import pandas as pd
from scipy.signal import butter, lfilter, iirnotch

def filter_data(data, f, butterworth_order = 4, btype='lowpass', fs=2000):
    emg_data = data.values[:,:EMG_shape[1]]
    nyquist = fs * 0.5
    if isinstance(f, int):
      fc = f/nyquist
    else:
      fc = list(f)
      for i in range(len(f)):
          fc[i] = fc[i]/nyquist
    b,a = butter(butterworth_order, fc, btype=btype)
    transpose = emg_data.T.copy()
    for i in range(len(transpose)):
        transpose[i] = (lfilter(b, a, transpose[i]))
    filtered = pd.DataFrame(transpose.T)
    return filtered

def notch_filter(data, f0, Q, fs=2000):
    emg_data = data.values[:,:EMG_shape[1]]
    b, a = iirnotch(f0, Q, fs)
    transpose = emg_data.T.copy()
    for i in range(len(transpose)):
        transpose[i] = (lfilter(b, a, transpose[i]))
    filtered = pd.DataFrame(transpose.T)
    return filtered
