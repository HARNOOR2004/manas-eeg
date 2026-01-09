import numpy as np
import pandas as pd
import json
import os
import time
from tqdm import tqdm

# ------------------------
# Load Electrode Selector
# ------------------------
def load_selector(path='artifacts/electrode_selector.json'):
    with open(path, 'r') as f:
        return json.load(f)

# ------------------------
# Feature Extraction Logic
# ------------------------
def extract_features(trials, selector, band_list=['alpha', 'beta', 'theta', 'gamma']):
    """
    For each trial, compute % energy change vs neutral baseline on relevant electrodes.

    Returns:
        DataFrame: one row per trial with features + metadata + emotion
    """
    rows = []
    neutral_energies = {}

    # Build neutral energy cache
    for trial in trials:
        if trial['emotion'] == 'neutral':
            s = trial['subject_id']
            for band in band_list:
                if (s, band) not in neutral_energies:
                    neutral_energies[(s, band)] = {}
                for e in range(32):
                    if band not in trial['selected_epoch_band']:
                        continue
                    
                    sig = trial['selected_epoch_band'][band][e]
                    en = np.sum(sig**2)
                    neutral_energies[(s, band)].setdefault(e, []).append(en)

    # Compute mean neutral energy
    neutral_avg = {
        (s, b): {e: np.mean(vals) for e, vals in ch_map.items()}
        for (s, b), ch_map in neutral_energies.items()
    }

    for trial in tqdm(trials, desc="Extracting features"):
        if trial['emotion'] == 'neutral':
            continue

        s = trial['subject_id']
        η = trial['emotion']
        tidx = trial['trial_index']
        feats = {
            'subject_id': s,
            'trial_index': tidx,
            'emotion': η
        }

        for band in band_list:
            selected_e = selector.get(s, {}).get(η, {}).get(band, [])
            for e in selected_e:
                sig = trial['selected_epoch_band'][band][e]
                en = np.sum(sig**2)
                base = neutral_avg.get((s, band), {}).get(e, 1e-6)
                pct_change = 100.0 * (en - base) / base
                feats[f'{band}_ch{e}'] = pct_change

        rows.append(feats)

    return pd.DataFrame(rows)

# ------------------------
# Save Feature CSV
# ------------------------
def save_features(df, path="artifacts/features.csv"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"✅ Saved features to {path}")
