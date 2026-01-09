import numpy as np
import json
import os
import time
from tqdm import tqdm
from collections import Counter, defaultdict

# ------------------------
# Numerator Group Delay (NGD)
# ------------------------
def compute_ngd(signal):
    """
    Computes Numerator Group Delay (NGD) for a 1D signal.

    Args:
        signal (np.ndarray): Time-domain signal (1D)

    Returns:
        ngd (np.ndarray): NGD spectrum
    """
    X = np.fft.fft(signal)
    N = len(X)
    n = np.arange(N)
    dX = np.fft.fft(signal * n)
    ngd = np.real(dX * np.conj(X)) / (np.abs(X)**2 + 1e-8)  # avoid division by zero
    return np.abs(ngd)

# ------------------------
# Epoch Energy Estimation
# ------------------------
def compute_energy(ngd_signal):
    """
    Computes energy of a signal (e.g., NGD spectrum)

    Args:
        ngd_signal (np.ndarray): 1D NGD spectrum

    Returns:
        float: total energy
    """
    return np.sum(np.square(ngd_signal))

# ------------------------
# ZTWBES Epoch Selection
# ------------------------
def select_epochs_ztd(trials, band='alpha', fs=128, epoch_len_sec=15):
    """
    Apply Zero-Time Window Based Epoch Selection (ZTWBES) using NGD and energy deviation.

    Args:
        trials (list): List of trial dictionaries containing 'band_signal', 'subject_id', etc.
        band (str): Frequency band to operate on (e.g., 'alpha')
        fs (int): Sampling rate (default: 128Hz)
        epoch_len_sec (int): Length of each epoch in seconds

    Returns:
        selected_epochs (list): List of trials with added 'selected_epoch_band' field
        elite_electrodes (dict): subject_id → set of most responsive electrodes
    """
    epoch_samples = fs * epoch_len_sec  # typically 1920
    selected_epochs = []
    energy_baseline = defaultdict(lambda: defaultdict(list))  # subject → channel → energy list
    elite_electrodes = defaultdict(set)

    # Step 1: Calculate neutral baseline energy per subject and electrode
    for trial in trials:
        if trial.get('emotion') == 'neutral':
            band_data = trial.get('band_signal', {}).get(band)
            if band_data is None:
                continue
            subject = trial['subject_id']
            for ch in range(32):
                ngd = compute_ngd(band_data[ch])
                e = compute_energy(ngd)
                energy_baseline[subject][ch].append(e)

    # Step 2: Compute average baseline
    avg_baseline = {
        s: {ch: np.mean(energies) for ch, energies in ch_map.items()}
        for s, ch_map in energy_baseline.items()
    }

    # Step 3: Epoch-level NGD energy difference and voting
    for trial in tqdm(trials, desc=f"Selecting epochs via NGD ({band})"):
        band_data = trial.get('band_signal', {}).get(band)
        if band_data is None:
            continue

        subject = trial['subject_id']
        trial_copy = trial.copy()
        frame_energy = np.zeros((4, 32))

        # Step 4: Evaluate each 15s frame (4 total)
        for i in range(4):
            start = i * epoch_samples
            end = start + epoch_samples
            for ch in range(32):
                frame = band_data[ch, start:end]
                ngd = compute_ngd(frame)
                e_frame = compute_energy(ngd)
                baseline = avg_baseline.get(subject, {}).get(ch, 1e-6)
                frame_energy[i, ch] = abs(e_frame - baseline)

        # Step 5: Electrode-wise best frame
        best_epochs = np.argmax(frame_energy, axis=0)  # shape: (32,)
        majority_frame = Counter(best_epochs).most_common(1)[0][0]

        # Step 6: Select common epoch
        trial_copy['selected_epoch_band'] = {
            band: band_data[:, majority_frame * epoch_samples:(majority_frame + 1) * epoch_samples]
        }

        for ch in range(32):
            if best_epochs[ch] == majority_frame:
                elite_electrodes[subject].add(ch)

        selected_epochs.append(trial_copy)

    return selected_epochs, elite_electrodes

# ------------------------
# Save Artifacts
# ------------------------
def save_epoch_selection(trials, elites, path_trials='artifacts/selected_epochs.pkl', path_elites='artifacts/elite_electrodes.json'):
    """
    Save selected epochs and elite electrodes to disk.

    Args:
        trials (list): Trials with 'selected_epoch_band' data
        elites (dict): subject_id → list of elite channels
    """
    import pickle
    os.makedirs(os.path.dirname(path_trials), exist_ok=True)
    
    with open(path_trials, 'wb') as f:
        pickle.dump(trials, f)

    with open(path_elites, 'w') as f:
        json.dump({k: list(v) for k, v in elites.items()}, f)

    print(f"📦 Saved selected epochs to {path_trials} and elite electrodes to {path_elites}")
