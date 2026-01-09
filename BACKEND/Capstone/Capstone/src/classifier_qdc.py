import pandas as pd
import numpy as np
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from tqdm import tqdm
import time
import os
import pickle
from collections import Counter

# ------------------------
# QDC One-vs-All Classifier with Voting
# ------------------------
def train_qdc_ova_with_voting(df, output_dir="artifacts/models/qdc"):
    os.makedirs(output_dir, exist_ok=True)
    labels = df['emotion'].unique()
    labels.sort()

    X = df.drop(columns=['subject_id', 'trial_index', 'emotion'])
    y = df['emotion']

    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    all_preds = []
    all_trues = []
    all_classifiers = []

    print("\n📊 Running 10-fold cross-validation...")
    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        classifiers = {}
        preds_per_label = {}

        # Train one QDC per emotion (One-vs-All)
        for label in labels:
            y_binary = (y_train == label).astype(int)
            clf = QuadraticDiscriminantAnalysis()
            clf.fit(X_train, y_binary)
            classifiers[label] = clf
            preds = clf.predict(X_test)
            preds_per_label[label] = preds

        # Majority voting per test sample
        pred_labels = []
        for i in range(len(X_test)):
            vote_counter = Counter()
            for label in labels:
                if preds_per_label[label][i] == 1:
                    vote_counter[label] += 1
            if vote_counter:
                chosen = vote_counter.most_common(1)[0][0]
            else:
                chosen = labels[0]  # fallback if no votes
            pred_labels.append(chosen)

        all_preds.extend(pred_labels)
        all_trues.extend(y_test.tolist())

        print(f"✅ Fold {fold} accuracy: {accuracy_score(y_test, pred_labels):.4f}")

        all_classifiers.append(classifiers)

    print("\n📈 Final Classification Report:")
    print(classification_report(all_trues, all_preds))
    print("\n📉 Confusion Matrix:")
    print(confusion_matrix(all_trues, all_preds))

    # Save model ensemble from all folds
    model_path = os.path.join(output_dir, "qdc_ova_models.pkl")
    with open(model_path, 'wb') as f:
        pickle.dump(all_classifiers, f)
    print(f"📦 Saved QDC models (all folds) to {model_path}")
