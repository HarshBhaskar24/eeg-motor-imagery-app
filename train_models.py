from pathlib import Path
import json
import re

import joblib
import mne
import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.integrate import trapezoid
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data" / "eegmmidb"
MODELS_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def bandpower(signal, sfreq, fmin, fmax):
    freqs, psd = welch(signal, fs=sfreq, nperseg=min(len(signal), 256))
    mask = (freqs >= fmin) & (freqs <= fmax)
    if not np.any(mask):
        return 0.0
    return trapezoid(psd[mask], freqs[mask])


def extract_features_from_epochs(epochs):
    epoch_data = epochs.get_data()
    sfreq = epochs.info["sfreq"]
    channel_names = epochs.ch_names
    rows = []

    for i in range(len(epoch_data)):
        row = {}
        for ch_idx, ch_name in enumerate(channel_names):
            sig = epoch_data[i, ch_idx, :]

            mu_power = bandpower(sig, sfreq, 8.0, 13.0)
            beta_power = bandpower(sig, sfreq, 13.0, 30.0)
            total_power = bandpower(sig, sfreq, 8.0, 30.0)

            row[f"{ch_name}_mu_power"] = mu_power
            row[f"{ch_name}_beta_power"] = beta_power
            row[f"{ch_name}_mu_relative"] = mu_power / total_power if total_power > 0 else 0.0
            row[f"{ch_name}_beta_relative"] = beta_power / total_power if total_power > 0 else 0.0
            row[f"{ch_name}_variance"] = float(np.var(sig))

        rows.append(row)

    return pd.DataFrame(rows)


def get_subject_id(filepath):
    match = re.search(r"S(\\d+)", filepath.stem, re.IGNORECASE)
    if match:
        return f"S{match.group(1)}"
    return filepath.parent.name


def is_target_run(filepath):
    stem = filepath.stem.upper()
    return any(run in stem for run in ["R04", "R08", "R12"])


def load_file_features(edf_path):
    raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
    events, event_id_map = mne.events_from_annotations(raw, verbose=False)

    target_event_id = {}
    if "T1" in event_id_map:
        target_event_id["T1"] = event_id_map["T1"]
    if "T2" in event_id_map:
        target_event_id["T2"] = event_id_map["T2"]

    if len(target_event_id) == 0:
        return None, None

    filtered_raw = raw.copy().filter(l_freq=8.0, h_freq=30.0, verbose=False)

    epochs = mne.Epochs(
        filtered_raw,
        events,
        event_id=target_event_id,
        tmin=0.0,
        tmax=4.0,
        baseline=None,
        preload=True,
        verbose=False,
    )

    if len(epochs) == 0:
        return None, None

    X = extract_features_from_epochs(epochs)

    y = []
    for code in epochs.events[:, 2]:
        if code == target_event_id.get("T1"):
            y.append(0)
        elif code == target_event_id.get("T2"):
            y.append(1)

    return X, np.array(y)


def build_dataset():
    all_X = []
    all_y = []
    all_groups = []

    edf_files = sorted(DATA_DIR.rglob("*.edf"))
    edf_files = [f for f in edf_files if is_target_run(f)]

    if not edf_files:
        raise FileNotFoundError(
            f"No EDF files found in {DATA_DIR}. Put runs 4, 8, and 12 EDF files there first."
        )

    for edf_file in edf_files:
        print(f"Processing {edf_file.name} ...")
        X, y = load_file_features(edf_file)

        if X is None or y is None or len(X) == 0:
            print(f"Skipping {edf_file.name} (no valid T1/T2 epochs)")
            continue

        subject_id = get_subject_id(edf_file)
        groups = [subject_id] * len(X)

        all_X.append(X)
        all_y.append(y)
        all_groups.extend(groups)

    if not all_X:
        raise RuntimeError("No usable files were processed.")

    X_all = pd.concat(all_X, ignore_index=True)
    y_all = np.concatenate(all_y)
    groups_all = np.array(all_groups)

    return X_all, y_all, groups_all


def train_and_evaluate():
    X, y, groups = build_dataset()

    unique_groups = np.unique(groups)

    if len(unique_groups) >= 2:
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        train_idx, test_idx = next(splitter.split(X, y, groups=groups))

        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        evaluation_note = "GroupShuffleSplit by subject (80/20)"
    else:
        print("Warning: only one subject found. Falling back to regular train_test_split.")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        evaluation_note = "train_test_split fallback used because only one subject was available"

    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight="balanced"
        ),
        "SVM": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("svc", SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=42)),
            ]
        ),
    }

    results = []
    metadata = {
        "dataset": "PhysioNet EEG Motor Movement/Imagery Dataset",
        "runs_used": [4, 8, 12],
        "classes": {"0": "imagined left fist", "1": "imagined right fist"},
        "preprocessing": {
            "bandpass_hz": [8, 30],
            "epoch_window_s": [0, 4]
        },
        "features": [
            "mu power (8-13 Hz)",
            "beta power (13-30 Hz)",
            "relative mu power",
            "relative beta power",
            "variance"
        ],
        "evaluation": evaluation_note
    }

    for idx, (model_name, model) in enumerate(models.items(), start=1):
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="weighted")
        cm = confusion_matrix(y_test, y_pred)

        model_path = MODELS_DIR / f"model_{idx}.pkl"
        joblib.dump(model, model_path)

        results.append(
            {
                "model": model_name,
                "accuracy": round(float(acc), 4),
                "f1_score": round(float(f1), 4),
                "confusion_matrix": cm.tolist(),
            }
        )

        metadata[model_name] = {
            "saved_file": model_path.name,
            "accuracy": round(float(acc), 4),
            "f1_score": round(float(f1), 4),
            "confusion_matrix": cm.tolist(),
        }

    results_df = pd.DataFrame(results)
    results_df.to_csv(RESULTS_DIR / "offline_model_results.csv", index=False)

    with open(MODELS_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("\\nTraining complete.")
    print(results_df)


if __name__ == "__main__":
    train_and_evaluate()