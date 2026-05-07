# EEG Motor Imagery Prediction App

Streamlit app for classifying **T1 (left fist imagery)** vs **T2 (right fist imagery)** from the PhysioNet EEG Motor Movement/Imagery Dataset using runs **R04, R08, and R12** .

## Method
- 8–30 Hz band-pass filter
- 0–4 s event-based epochs
- Features: mu power, beta power, relative power, variance
- Models: Random Forest and SVM, trained offline

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Note
The full EEG dataset is not included in this repository.