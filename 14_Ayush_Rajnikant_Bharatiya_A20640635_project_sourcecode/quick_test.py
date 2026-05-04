import warnings, os
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.makedirs("results/figures", exist_ok=True)
os.makedirs("results/models",  exist_ok=True)

from src.utils            import set_seed, save_results
from src.data_loader      import load_and_merge_csvs
from src.preprocessor     import preprocess
from src.feature_selection import select_features
from src.models.classical  import train_classical_models
from src.evaluator         import evaluate_all, plot_comparison

set_seed(42)

print("\n[QUICK TEST] Loading synthetic 5000-sample subset...")
df = load_and_merge_csvs("data/", sample_frac=1.0)
df = df.sample(5000, random_state=42).reset_index(drop=True)

X_bin, y_bin, X_multi, y_multi, le = preprocess(df)
X_b, X_m, cols = select_features(X_bin, y_bin, X_multi, n=15)

# Use fast RF settings for the test
from sklearn.ensemble import RandomForestClassifier
from src.preprocessor import split
from sklearn.metrics  import accuracy_score, f1_score

Xtr, Xte, ytr, yte = split(X_b, y_bin)
rf = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
rf.fit(Xtr, ytr)
yp = rf.predict(Xte)
print(f"\n  RF Binary  — Acc: {accuracy_score(yte,yp):.4f}  F1: {f1_score(yte,yp):.4f}")

Xtr_m, Xte_m, ytr_m, yte_m = split(X_m, y_multi)
rf_m = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
rf_m.fit(Xtr_m, ytr_m)
yp_m = rf_m.predict(Xte_m)
print(f"  RF Multi   — Acc: {accuracy_score(yte_m,yp_m):.4f}  "
      f"F1-macro: {f1_score(yte_m,yp_m,average='macro',zero_division=0):.4f}")

print("\n Quick test passed. Run main.py for the full pipeline.")
