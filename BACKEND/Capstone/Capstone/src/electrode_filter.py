import numpy as np
import json
import os
import time
from tqdm import tqdm
from collections import defaultdict

# ------------------------
# Electrode Relevance Filtering (Ŵ)
# ------------------------
def compute_energy(signal):
    """Computes the energy of a 1D signal."""
    return np.sum(np.square(signal))

def filter_responsive_electrodes(trials, elite_electrodes, band='alpha', alpha_thresh=0.5, beta_thresh=0.5):
    """
    For each subject, emotion, and band, determine relevant electrodes from elite set.

    Args:
        trials (list): List of trial dicts with keys: 'subject_id', 'emotion', 'selected_epoch_band'
        elite_electrodes (dict): subject_id → list of elite electrode indices
        band (str): One of 'theta', 'alpha', 'beta', 'gamma'
        alpha_thresh (float): Min probability of response
        beta_thresh (float): Min average energy change

    Returns:
        selector (dict): selector[s][emotion][band] = list of relevant electrodes
    """
    # Step 1: Collect baseline energy for neutral trials
    baseline = defaultdict(lambda: defaultdict(list))  # baseline[subject][electrode] = list of energy values

    for trial in trials:
        if trial['emotion'] == 'neutral':
            s = trial['subject_id']
            sig = trial['selected_epoch_band'].get(band)
            if sig is None:
                continue
            for e in range(sig.shape[0]):
                baseline[s][e].append(compute_energy(sig[e]))

    # Step 2: Organize non-neutral trials
    emotion_trials = defaultdict(lambda: defaultdict(list))  # [subject][emotion] → list of trials
    for trial in trials:
        s = trial['subject_id']
        η = trial['emotion']
        if η != 'neutral':
            emotion_trials[s][η].append(trial)

    # Step 3: Compute relevance selector
    selector = defaultdict(lambda: defaultdict(dict))  # selector[subject][emotion][band] = [electrodes]

    for s in tqdm(emotion_trials, desc=f"Filtering electrodes ({band})"):
        for η, trials_η in emotion_trials[s].items():
            relevant_electrodes = []
            elite = elite_electrodes.get(s, [])
            if not elite:
                continue

            for e in elite:
                baseline_energy = np.mean(baseline[s][e]) if baseline[s][e] else 1e-6
                deltas = []
                responses = []

                for t in trials_η:
                    sig_band = t['selected_epoch_band'].get(band)
                    if sig_band is None:
                        continue
                    energy = compute_energy(sig_band[e])
                    delta = abs(energy - baseline_energy)
                    deltas.append(delta)
                    responses.append(1 if delta > beta_thresh else 0)

                if len(responses) == 0:
                    continue

                rho = np.mean(responses)
                avg_delta = np.mean(deltas)

                if rho > alpha_thresh and avg_delta > beta_thresh:
                    relevant_electrodes.append(e)

            selector[s][η][band] = relevant_electrodes

    return selector


# ------------------------
# Save Electrode Selector
# ------------------------
def save_selector(selector, path="artifacts/electrode_selector.json"):
    """Saves the selector dictionary to a JSON file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    
    # Convert defaultdict to regular dict before saving
    def default_to_regular(d):
        if isinstance(d, defaultdict):
            d = {k: default_to_regular(v) for k, v in d.items()}
        return d

    selector_clean = default_to_regular(selector)

    with open(path, 'w') as f:
        json.dump(selector_clean, f, indent=2)
    print(f"📦 Saved electrode selector to {path}")
