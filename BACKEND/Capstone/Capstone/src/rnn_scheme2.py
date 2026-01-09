import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam
from tqdm import tqdm

# ------------------------
# Build multi-class RNN
# ------------------------
def build_multiclass_rnn(input_dim, n_classes):
    model = Sequential()
    model.add(SimpleRNN(3, activation='tanh', return_sequences=True, input_shape=(1, input_dim)))
    model.add(SimpleRNN(3, activation='tanh', return_sequences=True))
    model.add(SimpleRNN(3, activation='tanh'))
    model.add(Dense(n_classes, activation='softmax'))
    model.compile(optimizer=Adam(learning_rate=0.01), loss='categorical_crossentropy', metrics=['accuracy'])
    return model

# ------------------------
# RNN Scheme 2 — All-in-One
# ------------------------
def run_rnn_scheme2(df, n_folds=10, n_epochs=5):
    label_enc = LabelEncoder()
    y = label_enc.fit_transform(df['emotion'])
    X = df.drop(columns=['subject_id', 'trial_index', 'emotion']).values
    y_cat = to_categorical(y)
    class_names = label_enc.classes_

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    all_preds = []
    all_trues = []

    print("\n🧠 Running RNN Scheme 2 — Multiclass")
    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train_cat = y_cat[train_idx]
        y_test = y[test_idx]

        model = build_multiclass_rnn(X.shape[1], len(class_names))
        model.fit(X_train.reshape(-1, 1, X.shape[1]), y_train_cat, epochs=n_epochs, verbose=0)

        probs = model.predict(X_test.reshape(-1, 1, X.shape[1]))
        preds = np.argmax(probs, axis=1)

        all_preds.extend(preds)
        all_trues.extend(y_test.tolist())

        acc = accuracy_score(y_test, preds)
        print(f"✅ Fold {fold} Accuracy: {acc:.4f}")

    print("\n📈 Final Classification Report:")
    print(classification_report(all_trues, all_preds, target_names=class_names))
    print("\n📉 Confusion Matrix:")
    print(confusion_matrix(all_trues, all_preds))
