import pickle
import json
import pandas as pd
import time
import os

from src.utils import assign_emotions_to_dataframe
from src.data_loader import load_all_trials
from src.preprocessing import filter_trials_by_band
from src.epoch_ztwbes import select_epochs_ztd
from src.electrode_filter import filter_responsive_electrodes, save_selector
from src.feature_extractor import extract_features, save_features
from src.classifier_qdc import train_qdc_ova_with_voting
from src.rnn_scheme1 import run_rnn_scheme1
from src.rnn_scheme2 import run_rnn_scheme2

# ------------------------
# Main Pipeline Execution
# ------------------------
def main():
    start = time.time()

    print("\n📥 Loading DEAP data...")
    trials = load_all_trials()
    print(f"✅ Loaded {len(trials)} trials")

    print("\n🧠 Assigning emotions based on VAD...")
    trials = assign_emotions_to_dataframe(trials)

    print("\n🔬 Band-pass filtering trials...")
    filtered = filter_trials_by_band(trials)

    print("\n📈 Selecting epochs using ZTWBES...")
    selected_trials, elite_map = select_epochs_ztd(filtered)

    print("\n⚙️ Filtering electrodes (Ŵ)...")
    selector = filter_responsive_electrodes(selected_trials, elite_map)
    save_selector(selector)

    print("\n🧪 Extracting features...")
    df_features = extract_features(selected_trials, selector)
    save_features(df_features)

    print("\n🔍 Running QDC...")
    train_qdc_ova_with_voting(df_features)

    print("\n🔁 Running RNN Scheme 1...")
    run_rnn_scheme1(df_features)

    print("\n🤖 Running RNN Scheme 2...")
    run_rnn_scheme2(df_features)

    print(f"\n✅ Pipeline completed in {time.time() - start:.2f} seconds.")

if __name__ == '__main__':
    main()