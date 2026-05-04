# Network Intrusion Detection System — CICIDS2017

**CS 484 · Intro to Machine Learning · Illinois Tech**  
Ayush Rajnikant Bharatiya · A20640635

Comparative study of traditional ML vs deep learning for network intrusion detection using the [CICIDS2017](https://www.unb.ca/cic/datasets/ids-2017.html) dataset. Five models evaluated for **binary** (Benign vs Attack) and **multi-class** (15 attack categories) classification.

---

## Models

| Category       | Models                              |
|----------------|-------------------------------------|
| Traditional ML | Random Forest, XGBoost, SVM (LinearSVC) |
| Deep Learning  | 1D-CNN, LSTM                        |

---

## Repository Structure

```
├── 14_..._INTRO_TO_ML_REPORT.pdf        # Final report
├── 14_..._Project_presentation.pptx     # Slide deck
├── 14_..._project_sourcecode/           # All source code
│   ├── main.py                          # Full pipeline entry point
│   ├── quick_test.py                    # Smoke-test (RF only, ~60 s)
│   ├── app.py                           # Streamlit live-detection demo
│   ├── predict.py                       # Standalone prediction script
│   ├── requirements.txt
│   ├── data/                            # ← place CICIDS2017 CSVs here (not in repo)
│   ├── results/
│   │   ├── figures/                     # Generated plots (16 PNGs)
│   │   ├── models/                      # Saved models — not in repo (too large)
│   │   └── metrics.json
│   └── src/
│       ├── data_loader.py
│       ├── preprocessor.py
│       ├── feature_selection.py
│       ├── evaluator.py
│       ├── utils.py
│       └── models/
│           ├── classical.py             # RF, XGBoost, SVM
│           └── deep.py                  # 1D-CNN, LSTM
└── 14_..._results/                      # Pre-generated result figures
```

---

## Quick Start

```bash
cd 14_Ayush_Rajnikant_Bharatiya_A20640635_project_sourcecode

pip install -r requirements.txt

# Smoke-test (no GPU, ~60 s, RF only on 5k samples)
python quick_test.py

# Full pipeline (all 5 models)
python main.py

# Live detection demo (Streamlit UI)
streamlit run app.py
```

---

## Dataset

Download **CICIDS2017** from the [UNB CIC page](https://www.unb.ca/cic/datasets/ids-2017.html) and place the 8 CSV files in `data/`.

If no CSVs are found, a 20,000-sample synthetic dataset is auto-generated so the pipeline runs end-to-end without real data.

---

## Pipeline

1. **Load** — merge all weekly CSVs, standardise column names
2. **Preprocess** — drop inf/nan/duplicates, remove zero-variance cols, StandardScaler
3. **Feature selection** — correlation filter (|r| > 0.95) → RF importance top-N
4. **Train classical** — RF, XGBoost, SVM (binary + multi-class)
5. **Train deep** — 1D-CNN, LSTM with EarlyStopping + ReduceLROnPlateau
6. **Evaluate** — accuracy, precision, recall, F1, ROC-AUC; confusion matrices; ROC curves

---

## Key Results

See `14_..._results/figures/` for all generated plots and `results/metrics.json` for raw numbers.

---

## Requirements

```
numpy>=1.24  pandas>=2.0  scikit-learn>=1.3  xgboost>=2.0
tensorflow>=2.13  matplotlib>=3.7  seaborn>=0.12
imbalanced-learn>=0.11  joblib>=1.3
```

---

## License

[MIT](LICENSE)
