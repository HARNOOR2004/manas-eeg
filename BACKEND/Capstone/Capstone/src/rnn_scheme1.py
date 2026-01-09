import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam
from collections import Counter
from tqdm import tqdm
import os
import time

# ------------------------
# Build RNN model
# ------------------------
def build_rnn_model(input_dim):
    """
    Builds a 3-layer Simple RNN with sigmoid output.

    Args:
        input_dim (int): Number of input features

    Returns:
        Keras model
    """
    model = Sequential()
    model.add(SimpleRNN(3, activation='tanh', return_sequences=True, input_shape=(1, input_dim)))
    model.add(SimpleRNN(3, activation='tanh', return_sequences=True))
    model.add(SimpleRNN(3, activation='tanh'))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer=Adam(learning_rate=0.01), loss='binary_crossentropy', metrics=['accuracy'])
    return model

# ------------------------
# RNN Scheme 1 — One-vs-All
# ------------------------
def run_rnn_scheme1(df, n_folds=10, n_epochs=5):
    """
    Implements the One-vs-All RNN training scheme.

    Args:
        df (pd.DataFrame): Feature dataset with 'emotion' column and features
        n_folds (int): Number of folds for Stratified K-Fold CV
        n_epochs (int): Number of training epochs per classifier
    """
    labels = sorted(df['emotion'].unique())
    X = df.drop(columns=['subject_id', 'trial_index', 'emotion']).values
    y = df['emotion'].values

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    all_preds = []
    all_trues = []

    print("\n🧠 Running RNN Scheme 1 — One-vs-All")

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
        print(f"\n📦 Fold {fold}/{n_folds}")
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        label_models = {}
        label_preds = {}

        for label in labels:
            print(f"▶️ Training binary RNN for: {label}")
            y_bin = (y_train == label).astype(int)

            model = build_rnn_model(X.shape[1])
            model.fit(
                X_train.reshape(-1, 1, X.shape[1]),
                y_bin,
                epochs=n_epochs,
                verbose=0
            )

            preds = model.predict(X_test.reshape(-1, 1, X.shape[1]), verbose=0)
            label_preds[label] = preds.flatten()
            label_models[label] = model

        # Majority vote across classifiers
        pred_labels = []
        for i in range(len(X_test)):
            votes = {label: label_preds[label][i] for label in labels}
            chosen = max(votes.items(), key=lambda x: x[1])[0]
            pred_labels.append(chosen)

        all_preds.extend(pred_labels)
        all_trues.extend(y_test.tolist())

        acc = accuracy_score(y_test, pred_labels)
        print(f"✅ Fold {fold} Accuracy: {acc:.4f}")

    print("\n📈 Final Classification Report:")
    print(classification_report(all_trues, all_preds))
    print("\n📉 Confusion Matrix:")
    print(confusion_matrix(all_trues, all_preds))
