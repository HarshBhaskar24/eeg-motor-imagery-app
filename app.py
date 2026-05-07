import ast
import tempfile
from pathlib import Path

import joblib
import mne
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.integrate import trapezoid
from scipy.signal import welch
from sklearn.metrics import confusion_matrix

st.set_page_config(page_title="EEG Motor Imagery Prediction Application", layout="wide")

PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_CSV = PROJECT_DIR / "results" / "offline_model_results.csv"
MODEL_1_PATH = PROJECT_DIR / "models" / "model_1.pkl"
MODEL_2_PATH = PROJECT_DIR / "models" / "model_2.pkl"


def bandpower(signal, sfreq, fmin, fmax):
    freqs, psd = welch(signal, fs=sfreq, nperseg=min(len(signal), 256))
    mask = (freqs >= fmin) & (freqs <= fmax)
    if not np.any(mask):
        return 0.0
    return trapezoid(psd[mask], freqs[mask])


def safe_parse_confusion_matrix(value):
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        try:
            return ast.literal_eval(value)
        except Exception:
            return value
    return value


st.title("EEG Motor Imagery Prediction Application")
st.caption("Upload an EDF file from the PhysioNet EEG Motor Movement/Imagery Dataset.")

with st.sidebar:
    st.header("Project Info")
    st.write("Dataset: PhysioNet EEGMMIDB")
    st.write("Runs: R04, R08, R12")
    st.write("Classes: T1 Left, T2 Right")
    st.write("Band-pass: 8–30 Hz")
    st.write("Epoch window: 0–4 s")
    st.write("Features: mu, beta, relative power, variance")
    st.write("Models: Random Forest, SVM")

if RESULTS_CSV.exists():
    st.subheader("Offline Model Summary")
    offline_results_df = pd.read_csv(RESULTS_CSV)
    if "confusion_matrix" in offline_results_df.columns:
        offline_results_df["confusion_matrix"] = offline_results_df["confusion_matrix"].apply(
            safe_parse_confusion_matrix
        )
    st.dataframe(offline_results_df, use_container_width=True, hide_index=True)
else:
    st.warning("offline_model_results.csv not found. Run train_models.py first.")

uploaded_file = st.file_uploader("Upload EDF file", type=["edf"])

if uploaded_file is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".edf") as tmp_file:
        tmp_file.write(uploaded_file.read())
        temp_path = tmp_file.name

    raw = mne.io.read_raw_edf(temp_path, preload=True, verbose=False)

    st.subheader("File Information")
    info_col1, info_col2, info_col3 = st.columns(3)
    info_col1.metric("Sampling Frequency", f"{raw.info['sfreq']} Hz")
    info_col2.metric("Channels", len(raw.ch_names))
    info_col3.metric("Duration", f"{raw.times[-1]:.2f} sec")

    if raw.annotations is not None and len(raw.annotations) > 0:
        ann_df = pd.DataFrame(
            {
                "onset": raw.annotations.onset,
                "duration": raw.annotations.duration,
                "description": raw.annotations.description,
            }
        )
        st.subheader("Annotations")
        st.dataframe(ann_df, use_container_width=True, hide_index=True)

    st.subheader("EEG Signal")
    default_channel = raw.ch_names[0]
    if "C3.." in raw.ch_names:
        default_channel = "C3.."
    elif "Cz.." in raw.ch_names:
        default_channel = "Cz.."
    elif "C4.." in raw.ch_names:
        default_channel = "C4.."

    channel = st.selectbox("Choose channel", raw.ch_names, index=raw.ch_names.index(default_channel))

    raw_signal, times = raw.get_data(picks=[channel], return_times=True)
    filtered_preview = raw.copy().filter(l_freq=8.0, h_freq=30.0, verbose=False)
    filtered_signal, _ = filtered_preview.get_data(picks=[channel], return_times=True)

    signal_fig = go.Figure()
    signal_fig.add_trace(go.Scatter(x=times, y=raw_signal[0], mode="lines", name="Raw"))
    signal_fig.add_trace(go.Scatter(x=times, y=filtered_signal[0], mode="lines", name="Filtered"))
    signal_fig.update_layout(
        title=f"Raw vs Filtered Signal - {channel}",
        xaxis_title="Time (s)",
        yaxis_title="Amplitude",
        height=380,
        margin=dict(l=20, r=20, t=50, b=20),
    )
    st.plotly_chart(signal_fig, use_container_width=True)

    events, event_id_map = mne.events_from_annotations(raw, verbose=False)

    target_event_id = {}
    if "T1" in event_id_map:
        target_event_id["T1"] = event_id_map["T1"]
    if "T2" in event_id_map:
        target_event_id["T2"] = event_id_map["T2"]

    st.subheader("Epoch Extraction")

    if len(target_event_id) == 0:
        st.error("No T1 or T2 events found in this file.")
    else:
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

        epoch_codes = epochs.events[:, 2]
        t1_count = int(sum(epoch_codes == target_event_id.get("T1", -999)))
        t2_count = int(sum(epoch_codes == target_event_id.get("T2", -999)))

        epoch_col1, epoch_col2, epoch_col3 = st.columns(3)
        epoch_col1.metric("Total Epochs", len(epochs))
        epoch_col2.metric("T1 Epochs", t1_count)
        epoch_col3.metric("T2 Epochs", t2_count)

        epoch_data = epochs.get_data()
        sfreq = epochs.info["sfreq"]
        channel_names = epochs.ch_names

        feature_rows = []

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

            feature_rows.append(row)

        feature_df = pd.DataFrame(feature_rows)

        st.subheader("Feature Extraction")
        feat_col1, feat_col2 = st.columns(2)
        feat_col1.metric("Feature Rows", feature_df.shape[0])
        feat_col2.metric("Feature Columns", feature_df.shape[1])

        with st.expander("Feature Preview"):
            st.dataframe(feature_df.head(3), use_container_width=True, hide_index=True)

        st.subheader("Model Inference")
        model_choice = st.selectbox("Choose model", ["Random Forest", "SVM"])

        model_path = MODEL_1_PATH if model_choice == "Random Forest" else MODEL_2_PATH

        if not model_path.exists():
            st.error(f"Model file not found: {model_path}")
        else:
            model = joblib.load(model_path)
            predictions = model.predict(feature_df)

            label_map = {0: "Left", 1: "Right"}
            predicted_labels = [label_map[int(p)] for p in predictions]

            ground_truth_labels = []
            for code in epochs.events[:, 2]:
                if code == target_event_id.get("T1"):
                    ground_truth_labels.append("Left")
                elif code == target_event_id.get("T2"):
                    ground_truth_labels.append("Right")
                else:
                    ground_truth_labels.append("Unknown")

            results_df = pd.DataFrame(
                {
                    "Epoch": list(range(len(predicted_labels))),
                    "Ground Truth": ground_truth_labels,
                    "Predicted": predicted_labels,
                }
            )
            results_df["Correct"] = results_df["Ground Truth"] == results_df["Predicted"]

            acc_col1, acc_col2 = st.columns(2)
            acc_col1.metric("Uploaded File Accuracy", f"{results_df['Correct'].mean():.2f}")
            acc_col2.metric("Selected Model", model_choice)

            st.subheader("Prediction Results")
            st.dataframe(results_df, use_container_width=True, hide_index=True)

            timeline_df = results_df.copy()
            timeline_df["Ground Truth Num"] = timeline_df["Ground Truth"].map({"Left": 0, "Right": 1})
            timeline_df["Predicted Num"] = timeline_df["Predicted"].map({"Left": 0, "Right": 1})

            timeline_fig = go.Figure()
            timeline_fig.add_trace(
                go.Scatter(
                    x=timeline_df["Epoch"],
                    y=timeline_df["Ground Truth Num"],
                    mode="lines+markers",
                    name="Ground Truth",
                )
            )
            timeline_fig.add_trace(
                go.Scatter(
                    x=timeline_df["Epoch"],
                    y=timeline_df["Predicted Num"],
                    mode="lines+markers",
                    name="Predicted",
                )
            )
            timeline_fig.update_layout(
                title="Prediction Timeline",
                xaxis_title="Epoch",
                yaxis_title="Class",
                yaxis=dict(
                    tickmode="array",
                    tickvals=[0, 1],
                    ticktext=["Left", "Right"],
                ),
                height=360,
                margin=dict(l=20, r=20, t=50, b=20),
            )
            st.plotly_chart(timeline_fig, use_container_width=True)

            valid_mask = results_df["Ground Truth"].isin(["Left", "Right"])
            y_true = results_df.loc[valid_mask, "Ground Truth"]
            y_pred = results_df.loc[valid_mask, "Predicted"]

            cm = confusion_matrix(y_true, y_pred, labels=["Left", "Right"])
            cm_df = pd.DataFrame(
                cm,
                index=["True Left", "True Right"],
                columns=["Pred Left", "Pred Right"],
            )

            st.subheader("Confusion Matrix")
            st.dataframe(cm_df, use_container_width=True)