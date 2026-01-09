import numpy as np
from scipy.signal import butter, filtfilt
from tqdm import tqdm
import os
import pickle
import time
import pandas as pd

# ------------------------
# Constants and Configs
# ------------------------
FS = 128  # Sampling rate (Hz)
BANDS = {
    'theta': (4, 7),
    'alpha': (8, 12),
    'beta': (12, 36),
    'gamma': (36, 42)
}

# ------------------------
# Butterworth Bandpass Filter
# ------------------------
def bandpass_filter(signal, lowcut, highcut, fs=FS, order=4):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return filtfilt(b, a, signal)

# ------------------------
# Band-pass Filter All Trials
# ------------------------
def filter_trials_by_band(trials):
    """
    Applies bandpass filters to EEG trials across 32 channels and 4 bands.

    Parameters:
        trials (list of dict OR pd.DataFrame): Trials with 'signal' key per record.

    Returns:
        list of dict: Filtered trials with 'band_signal' dictionary added.
    """
    if isinstance(trials, pd.DataFrame):
        trials = trials.to_dict(orient="records")

    print("🔬 Applying bandpass filtering per trial and band...")
    filtered_trials = []

    for trial in tqdm(trials, desc="Filtering trials"):
        signal = trial['signal']  # shape: (32, 8064)
        trial_copy = trial.copy()
        trial_copy['band_signal'] = {}

        for band_name, (low, high) in BANDS.items():
            filtered = []
            for ch in range(32):  # EEG channels only
                raw = signal[ch]
                filtered_signal = bandpass_filter(raw, low, high)
                filtered.append(filtered_signal)
            trial_copy['band_signal'][band_name] = np.array(filtered)

        filtered_trials.append(trial_copy)

    return filtered_trials

# ------------------------
# Full Band Filter Pipeline (Legacy/Optional)
# ------------------------
def band_filter_trials(trials, fs=FS):
    """
    For each trial in the dataset, apply bandpass filtering across all EEG channels.

    Adds a 'filtered' key: { band_name: ndarray (32, 8064) }

    This is redundant with `filter_trials_by_band()` — use one consistently.
    """
    filtered_trials = []
    start_time = time.time()

    for trial in tqdm(trials, desc="Filtering EEG signals by band"):
        raw_signal = trial['signal']
        band_signals = {}
        for band, (low, high) in BANDS.items():
            filtered_channels = np.array([
                bandpass_filter(ch, low, high, fs=fs)
                for ch in raw_signal
            ])  # shape: (32, 8064)
            band_signals[band] = filtered_channels

        trial['filtered'] = band_signals
        filtered_trials.append(trial)

    elapsed = time.time() - start_time
    print(f"✅ Band-pass filtering completed in {elapsed:.2f} seconds.")
    return filtered_trials

# ------------------------
# Save Filtered Trials
# ------------------------
def save_filtered_trials(filtered_trials, path="artifacts/filtered_trials.pkl"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(filtered_trials, f)
    print(f"📦 Saved filtered EEG trials to {path}")
