# CICIDS2017 — Network Intrusion Detection System
### CS 484 Machine Learning for Security | Ayush Rajnikant Bharatiya (A20640635)

---

## Project Overview
Comparative study of traditional ML vs deep learning for network intrusion detection using the **CICIDS2017** dataset. Models evaluated for both **binary** (Benign vs Attack) and **multi-class** (15 attack categories) classification.

### Models
| Category | Models |
|---|---|
| Traditional ML | Random Forest, XGBoost, SVM (LinearSVC) |
| Deep Learning  | 1D-CNN, LSTM |
    
---

## Project Structure
```
cicids_pipeline/
├── main.py                   # Full pipeline entry point
├── quick_test.py             # Fast smoke-test (no GPU needed)
├── app.py                    # Streamlit live detection demo
├── requirements.txt
├── data/                     # ← Put CICIDS2017 CSVs here
├── results/
│   ├── figures/              # All generated plots
│   ├── models/               # Saved model files
│   └── metrics.json          # Final metrics
└── src/
    ├── data_loader.py        # CSV loading + synthetic fallback
    ├── preprocessor.py       # Cleaning, scaling, splitting
    ├── feature_selection.py  # Correlation filter + RF importance
    ├── evaluator.py          # Metrics, confusion matrices, ROC curves
    ├── utils.py              # Seeds, JSON serialisation
    └── models/
        ├── classical.py      # RF, XGBoost, SVM
        └── deep.py           # 1D-CNN, LSTM (TensorFlow/Keras)
```

---

## Setup

```bash
pip install -r requirements.txt
```

---

## Dataset

Download **CICIDS2017** from:
> https://www.unb.ca/cic/datasets/ids-2017.html

Place all 8 CSV files inside the `data/` folder.

If no CSVs are found, a 20,000-sample synthetic dataset is auto-generated so the pipeline can run end-to-end.

---

## Running

```bash
# Full pipeline (all 5 models, all data)
python main.py

# Quick smoke-test (RF only, 5k samples, ~60s)
python quick_test.py

# Streamlit live detection demo
streamlit run app.py
```

### Config (top of `main.py`)
| Variable | Default | Description |
|---|---|---|
| `DATA_DIR` | `"data/"` | Folder with CICIDS2017 CSVs |
| `SAMPLE_FRAC` | `1.0` | Fraction of data to use (e.g. 0.2 for quick run) |
| `N_FEATURES` | `20` | Top-N features to keep after selection |
| `RANDOM_SEED` | `42` | Global random seed |

### Live Detection Demo (`app.py`)

Interactive Streamlit UI for running trained models against pre-built network traffic scenarios.

| Feature | Detail |
|---|---|
| Scenarios | Normal browsing, DoS Hulk, DDoS, Port Scan, SSH brute force, FTP transfer |
| Models | RF, XGBoost, SVM, 1D-CNN, LSTM (loads from `results/models/`) |
| Output | Binary + multi-class prediction, per-model confidence, bar chart |
| Fallback | Simulated results if no trained models found |

Requires trained models in `results/models/`. Run `main.py` first or the app uses fallback confidence values.

---

## Pipeline Steps

1. **Data Loading** — merge all weekly CSVs, standardise column names
2. **Preprocessing** — drop inf/nan/duplicates, remove zero-variance cols, StandardScaler
3. **Feature Selection** — correlation filter (|r| > 0.95) → RF importance top-N
4. **Classical Training** — RF, XGBoost, SVM on binary + multi-class
5. **Deep Learning Training** — 1D-CNN, LSTM with EarlyStopping + ReduceLROnPlateau
6. **Evaluation** — accuracy, precision, recall, F1, ROC-AUC; confusion matrices; ROC curves

---

## Output Figures

| File | Description |
|---|---|
| `feature_importances.png` | Top-N RF feature importance bar chart |
| `correlation_heatmap.png` | Pearson correlation heatmap of selected features |
| `cm_{model}_binary.png` | Binary confusion matrix per model |
| `cm_{model}_multi.png` | Multi-class confusion matrix per model |
| `roc_curves.png` | Overlaid ROC curves for all binary classifiers |
| `model_comparison.png` | Side-by-side bar chart of all metrics |
| `training_time.png` | Training time comparison |

---

## Architecture Details

### 1D-CNN
```
Input(n_features, 1)
→ Conv1D(64, k=3, ReLU) → BatchNorm → MaxPool
→ Conv1D(128, k=3, ReLU) → BatchNorm → GlobalAvgPool
→ Dense(128, ReLU) → Dropout(0.3)
→ Output (sigmoid / softmax)
```

### LSTM
```
Input(n_features, 1)
→ LSTM(128, return_sequences=True) → Dropout(0.3)
→ LSTM(64) → Dropout(0.3)
→ Dense(64, ReLU)
→ Output (sigmoid / softmax)
```

---

## Notes
- SVM uses `LinearSVC` wrapped in `CalibratedClassifierCV` to enable `predict_proba` for ROC-AUC
- Class imbalance is handled via `class_weight="balanced"` in RF and SVM
- Deep models use EarlyStopping (patience=5) and ReduceLROnPlateau
- All models are saved: `.pkl` for classical, `.keras` for deep
