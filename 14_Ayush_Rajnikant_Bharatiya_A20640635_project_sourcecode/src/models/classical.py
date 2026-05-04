import time
import numpy  as np
from sklearn.ensemble         import RandomForestClassifier
from sklearn.svm              import LinearSVC
from sklearn.pipeline         import make_pipeline
from sklearn.preprocessing    import StandardScaler
from sklearn.calibration      import CalibratedClassifierCV
from xgboost                  import XGBClassifier
from sklearn.model_selection  import StratifiedKFold, cross_val_score
import joblib

from src.preprocessor import split


def train_classical_models(X_bin, y_bin, X_multi, y_multi, seed=42) -> dict:
    results = {}

    configs = [
        ("Random Forest",
         RandomForestClassifier(n_estimators=200, max_depth=None,
                                min_samples_leaf=2, n_jobs=-1,
                                random_state=seed, class_weight="balanced")),
        ("XGBoost",
         XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                       subsample=0.8, colsample_bytree=0.8,
                       use_label_encoder=False, eval_metric="logloss",
                       random_state=seed, n_jobs=-1)),
        ("SVM",
         CalibratedClassifierCV(
             LinearSVC(C=1.0, max_iter=500, random_state=seed),
         )),
    ]

    for name, clf in configs:
        print(f"\n    ▸ {name}")

        Xtr_b, Xte_b, ytr_b, yte_b = split(X_bin, y_bin, seed=seed)
        t0 = time.time()
        clf_b = _clone(clf, seed)
        clf_b.fit(Xtr_b, ytr_b)
        train_time_b = time.time() - t0

        y_pred_b  = clf_b.predict(Xte_b)
        try:
            y_prob_b = clf_b.predict_proba(Xte_b)[:, 1]
        except Exception:
            y_prob_b = None

        Xtr_m, Xte_m, ytr_m, yte_m = split(X_multi, y_multi, seed=seed)
        clf_m = _clone(clf, seed)
        t0 = time.time()
        clf_m.fit(Xtr_m, ytr_m)
        train_time_m = time.time() - t0

        y_pred_m = clf_m.predict(Xte_m)

        safe_name = name.lower().replace(" ", "_")
        joblib.dump(clf_b, f"results/models/{safe_name}_binary.pkl")
        joblib.dump(clf_m, f"results/models/{safe_name}_multi.pkl")

        results[name] = {
            "binary":  dict(y_true=yte_b, y_pred=y_pred_b, y_prob=y_prob_b,
                            train_time=train_time_b),
            "multi":   dict(y_true=yte_m, y_pred=y_pred_m,
                            train_time=train_time_m),
        }
        print(f"      Binary  train time: {train_time_b:.1f}s")
        print(f"      Multi   train time: {train_time_m:.1f}s")

    return results


def _clone(clf, seed):
    import copy
    return copy.deepcopy(clf)
