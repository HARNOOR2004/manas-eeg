import os
import pickle
import numpy as np
import pandas as pd
from tqdm import tqdm
import time

# ------------------------
# Global Data Path
# ------------------------
DATA_DIR = r"D:\dataSets\sedar\Sedar_gold_and_precious_metals\data_preprocessed_python\data_preprocessed_python"


# ------------------------
# Load All Trials into DataFrame
# ------------------------
def load_all_trials(data_dir=DATA_DIR):
    """
    Loads DEAP dataset trials into a pandas DataFrame with EEG signals and VAD labels.

    Args:
        data_dir (str): Path to directory with .dat files.

    Returns:
        pd.DataFrame with columns:
            - subject_id (str)
            - trial_index (int)
            - signal (ndarray): shape (32, 8064)
            - valence, arousal, dominance, liking (float)
    """
    trials = []

    for file in tqdm(sorted(os.listdir(data_dir)), desc="Loading subject files"):
        if not file.endswith(".dat") or not file.startswith("s"):
            continue

        subject_id = file[:-4]  # e.g., s01
        file_path = os.path.join(data_dir, file)

        with open(file_path, 'rb') as f:
            subject_data = pickle.load(f, encoding='latin1')

        data = subject_data['data'][:, :32, :]    # shape: (40 trials, 32 channels, 8064 samples)
        labels = subject_data['labels']           # shape: (40, 4)

        for trial_index in range(data.shape[0]):
            trial = {
                'subject_id': subject_id,
                'trial_index': trial_index,
                'signal': data[trial_index],      # shape: (32, 8064)
                'valence': labels[trial_index][0],
                'arousal': labels[trial_index][1],
                'dominance': labels[trial_index][2],
                'liking': labels[trial_index][3]
            }
            trials.append(trial)

    print(f"✅ Loaded {len(trials)} trials from {len(trials)//40} subjects.")
    return pd.DataFrame(trials)


# ------------------------
# Optional Raw Loader
# ------------------------
def load_deap_dataset(data_dir=DATA_DIR):
    """
    Loads DEAP .dat files into a list of dicts (instead of DataFrame).

    Args:
        data_dir (str): Folder with s01.dat to s32.dat

    Returns:
        list of dict: with keys subject_id, trial_index, signal, valence, arousal, dominance, liking
    """
    all_data = []
    files = sorted([f for f in os.listdir(data_dir) if f.endswith(".dat") and f.startswith("s")])
    start_time = time.time()

    for file in tqdm(files, desc="Loading DEAP subjects"):
        subject_id = file[:-4]
        file_path = os.path.join(data_dir, file)

        with open(file_path, 'rb') as f:
            subject_data = pickle.load(f, encoding='latin1')

        signals = subject_data['data'][:, :32, :]  # shape (40, 32, 8064)
        labels = subject_data['labels']            # shape (40, 4)

        for i in range(40):
            entry = {
                'subject_id': subject_id,
                'trial_index': i,
                'signal': signals[i],  # shape (32, 8064)
                'valence': labels[i, 0],
                'arousal': labels[i, 1],
                'dominance': labels[i, 2],
                'liking': labels[i, 3],
            }
            all_data.append(entry)

    elapsed = time.time() - start_time
    print(f"✅ Loaded {len(all_data)} trials from {len(files)} subjects in {elapsed:.2f} seconds.")
    return all_data
