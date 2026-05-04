import os, json, random
import numpy as np


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass


class _NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer,)):    return int(obj)
        if isinstance(obj, (np.floating,)):   return float(obj)
        if isinstance(obj, np.ndarray):       return obj.tolist()
        return super().default(obj)


def save_results(all_results: dict, path: str):
    clean = {}
    for model, tasks in all_results.items():
        clean[model] = {}
        for task, d in tasks.items():
            clean[model][task] = {
                k: v for k, v in d.items()
                if k not in ("y_true", "y_pred", "y_prob")
            }
    with open(path, "w") as f:
        json.dump(clean, f, indent=2, cls=_NpEncoder)
    print(f"  Saved: {path}")
