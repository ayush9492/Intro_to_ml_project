import warnings
warnings.filterwarnings("ignore")

from src.data_loader    import load_and_merge_csvs
from src.preprocessor  import preprocess
from src.feature_selection import select_features
from src.models.classical  import train_classical_models
from src.models.deep       import train_deep_models
from src.evaluator         import evaluate_all, plot_comparison
from src.utils             import set_seed, save_results
 
import os
os.makedirs("results/figures", exist_ok=True)
os.makedirs("results/models",  exist_ok=True)

DATA_DIR    = "data/"         
SAMPLE_FRAC = 0.2           
RANDOM_SEED = 42
N_FEATURES  = 20             

def main():
    set_seed(RANDOM_SEED)

    print("\n" + "="*60)
    print("  CICIDS2017 — Network Intrusion Detection Pipeline")
    print("="*60)

    print("\n[1/6] Loading & merging CSVs ...")
    df = load_and_merge_csvs(DATA_DIR, sample_frac=SAMPLE_FRAC)
    print(f"      Shape: {df.shape}")
    print(f"      Label distribution:\n{df['Label'].value_counts()}")

    print("\n[2/6] Preprocessing ...")
    X_bin,  y_bin,  X_multi, y_multi, le = preprocess(df)
    print(f"      Binary classes  : {sorted(set(y_bin))}")
    print(f"      Multi classes   : {le.classes_}")

    print(f"\n[3/6] Selecting top-{N_FEATURES} features ...")
    X_bin_sel, X_multi_sel, selected_cols = select_features(
        X_bin, y_bin, X_multi, n=N_FEATURES
    )

    print("\n[4/6] Training classical models (RF, XGBoost, SVM) ...")
    classical_results = train_classical_models(
        X_bin_sel, y_bin, X_multi_sel, y_multi,
        seed=RANDOM_SEED
    )

    print("\n[5/6] Training deep learning models (1D-CNN, LSTM) ...")
    deep_results = train_deep_models(
        X_bin_sel, y_bin, X_multi_sel, y_multi,
        seed=RANDOM_SEED
    )

    print("\n[6/6] Evaluating & generating plots ...")
    all_results = {**classical_results, **deep_results}
    evaluate_all(all_results, le)
    plot_comparison(all_results)

    save_results(all_results, "results/metrics.json")
    print("\n Pipeline complete — check results/ folder")

if __name__ == "__main__":
    main()
