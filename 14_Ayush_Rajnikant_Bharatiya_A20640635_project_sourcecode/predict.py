import os, sys, warnings, argparse
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy  as np
import pandas as pd
import joblib

ATTACK_LABELS = [
    "BENIGN", "Bot", "DDoS", "DoS GoldenEye", "DoS Hulk",
    "DoS Slowhttptest", "DoS slowloris", "FTP-Patator", "Heartbleed",
    "Infiltration", "PortScan", "SSH-Patator",
    "Web Attack - Brute Force", "Web Attack - Sql Injection",
    "Web Attack - XSS"
]

ATTACK_EMOJI = {
    "BENIGN":                    "✅",
    "Bot":                       "🤖",
    "DDoS":                      "🌊",
    "DoS GoldenEye":             "👁️",
    "DoS Hulk":                  "💥",
    "DoS Slowhttptest":          "⏳",
    "DoS slowloris":             "🐌",
    "FTP-Patator":               "🔑",
    "Heartbleed":                "💔",
    "Infiltration":              "🕵️",
    "PortScan":                  "🔍",
    "SSH-Patator":               "🔐",
    "Web Attack - Brute Force":  "🪓",
    "Web Attack - Sql Injection":"🗄️",
    "Web Attack - XSS":          "💻",
}

EXAMPLE_FLOWS = {
    "Normal Web Browsing": {
        "label": "BENIGN",
        "features": [45230, 12, 15, 1840, 8920,
                     153.3, 594.7, 238450.2, 594.8,
                     1682.4, 3240.1, 2980.5, 1, 1,
                     1, 1, 25, 0, 0, 394.2]
    },
    "DoS Hulk Attack": {
        "label": "DoS Hulk",
        "features": [892, 1842, 0, 294720, 0,
                     160.0, 0, 3303475.3, 20651.9,
                     48.4, 96.8, 0, 1, 0,
                     0, 1842, 0, 0, 0, 80.0]
    },
    "DDoS Attack": {
        "label": "DDoS",
        "features": [234, 3920, 0, 627200, 0,
                     160.0, 0, 12682051.3, 79230.8,
                     12.6, 25.2, 0, 0, 0,
                     0, 3920, 0, 0, 0, 80.0]
    },
    "Port Scan": {
        "label": "PortScan",
        "features": [3, 1, 0, 0, 0,
                     0, 0, 0, 333333.3,
                     0, 0, 0, 0, 0,
                     0, 1, 0, 0, 0, 0]
    },
    "SSH Brute Force": {
        "label": "SSH-Patator",
        "features": [18420, 24, 22, 3840, 6820,
                     160.0, 310.0, 578.7, 2.5,
                     8372.4, 16820.3, 17940.2, 24, 22,
                     1, 1, 46, 0, 0, 232.4]
    },
    "FTP File Download": {
        "label": "BENIGN",
        "features": [234500, 45, 892, 3600, 1340800,
                     80.0, 1502.0, 5729.2, 4.0,
                     249415.2, 5320.8, 263.4, 2, 45,
                     1, 1, 937, 0, 0, 1435.0]
    },
}

FEATURE_NAMES = [
    "Flow Duration", "Total Fwd Packets", "Total Bwd Packets",
    "Total Length Fwd Packets", "Total Length Bwd Packets",
    "Fwd Packet Length Mean", "Bwd Packet Length Mean",
    "Flow Bytes/s", "Flow Packets/s",
    "Flow IAT Mean", "Fwd IAT Mean", "Bwd IAT Mean",
    "Fwd PSH Flags", "Bwd PSH Flags",
    "FIN Flag Count", "SYN Flag Count", "ACK Flag Count",
    "URG Flag Count", "RST Flag Count",
    "Average Packet Size"
]

def load_all_models(model_dir="results/models"):
    """Load all saved models from results/models/"""
    models = {}

    # Classical models
    classical = {
        "Random Forest": "random_forest",
        "XGBoost":       "xgboost",
        "SVM":           "svm",
    }
    for name, fname in classical.items():
        bp = os.path.join(model_dir, f"{fname}_binary.pkl")
        mp = os.path.join(model_dir, f"{fname}_multi.pkl")
        if os.path.exists(bp) and os.path.exists(mp):
            models[name] = {
                "binary": joblib.load(bp),
                "multi":  joblib.load(mp),
                "type":   "classical"
            }
            print(f" Loaded {name}")
        else:
            print(f"  {name} not found (run main.py first)")

    # Deep learning models
    try:
        import tensorflow as tf
        deep = {
            "1D-CNN": "1dcnn",
            "LSTM":   "lstm",
        }
        for name, fname in deep.items():
            bp = os.path.join(model_dir, f"{fname}_binary.keras")
            mp = os.path.join(model_dir, f"{fname}_multi.keras")
            if os.path.exists(bp) and os.path.exists(mp):
                models[name] = {
                    "binary": tf.keras.models.load_model(bp),
                    "multi":  tf.keras.models.load_model(mp),
                    "type":   "deep"
                }
                print(f" Loaded {name}")
            else:
                print(f"  {name} not found (run main.py first)")
    except ImportError:
        print(" TensorFlow not installed — skipping deep models")

    return models


def predict(models, features_20):
    """
    Run all loaded models on a single feature vector.

    Input:
        features_20 → list or array of 20 numbers

    Output:
        dict of results per model
    """
    arr = np.array(features_20, dtype=float).reshape(1, -1)
    results = {}

    for name, obj in models.items():
        try:
            if obj["type"] == "classical":
                binary_pred  = obj["binary"].predict(arr)[0]
                binary_proba = obj["binary"].predict_proba(arr)[0]
                multi_pred   = obj["multi"].predict(arr)[0]
                multi_proba  = obj["multi"].predict_proba(arr)[0]

            else:
                arr_3d = arr.reshape(1, 20, 1)

                # Binary
                out_b       = obj["binary"].predict(arr_3d, verbose=0)
                prob1       = float(out_b[0][0])
                binary_pred = 1 if prob1 >= 0.5 else 0
                binary_proba = np.array([1 - prob1, prob1])

                # Multi-class
                out_m      = obj["multi"].predict(arr_3d, verbose=0)
                multi_pred = int(np.argmax(out_m[0]))
                multi_proba = out_m[0]

            binary_label = "ATTACK" if binary_pred == 1 else "BENIGN"
            binary_conf  = float(np.max(binary_proba))

            if multi_pred < len(ATTACK_LABELS):
                multi_label = ATTACK_LABELS[multi_pred]
            else:
                multi_label = "Unknown"
            multi_conf = float(np.max(multi_proba))

            results[name] = {
                "binary_label": binary_label,
                "binary_conf":  binary_conf,
                "multi_label":  multi_label,
                "multi_conf":   multi_conf,
                "is_attack":    binary_pred == 1,
            }

        except Exception as e:
            results[name] = {"error": str(e)}

    return results


def print_results(results, true_label=None):
    """Pretty print prediction results."""
    print("\n" + "="*65)
    print(" INTRUSION DETECTION RESULTS")
    print("="*65)

    if true_label:
        emoji = ATTACK_EMOJI.get(true_label, "❓")
        print(f"  Expected Label : {emoji}  {true_label}")
        print("-"*65)

    for model_name, res in results.items():
        if "error" in res:
            print(f"  {model_name:15s} → ERROR: {res['error']}")
            continue

        b_label = res["binary_label"]
        b_conf  = res["binary_conf"]
        b_icon  = "🚨" if res["is_attack"] else "✅"

        m_label = res["multi_label"]
        m_conf  = res["multi_conf"]
        m_emoji = ATTACK_EMOJI.get(m_label, "❓")

        correct = ""
        if true_label:
            expected_binary = "ATTACK" if true_label != "BENIGN" else "BENIGN"
            correct = " ✓" if b_label == expected_binary else " ✗"

        print(f"\n {model_name}{correct}")
        print(f"     Binary    : {b_icon}  {b_label} ({b_conf:.1%} confidence)")
        print(f"     Attack Type: {m_emoji}  {m_label} ({m_conf:.1%} confidence)")

    print("\n" + "="*65)

    attack_votes = sum(1 for r in results.values()
                       if "error" not in r and r["is_attack"])
    total_votes  = sum(1 for r in results.values() if "error" not in r)

    if total_votes > 0:
        verdict = "ATTACK DETECTED" if attack_votes > total_votes/2 else "TRAFFIC IS SAFE"
        print(f"\n  FINAL VERDICT ({attack_votes}/{total_votes} models say ATTACK):")
        print(f"  {verdict}")

        if attack_votes > 0:
            attack_types = [r["multi_label"] for r in results.values()
                           if "error" not in r and r["is_attack"]]
            if attack_types:
                from collections import Counter
                most_common = Counter(attack_types).most_common(1)[0][0]
                emoji = ATTACK_EMOJI.get(most_common, "❓")
                print(f"  Most likely: {emoji}  {most_common}")

    print("="*65 + "\n")


def run_demo(models):
    print("  DEMO MODE — Testing 6 Example Network Flows")

    correct = 0
    total   = 0

    for flow_name, flow_data in EXAMPLE_FLOWS.items():
        print(f"\n\n{'─'*65}")
        print(f" FLOW: {flow_name}")
        print(f"{'─'*65}")

        feats = flow_data["features"]
        print(f"  Flow Duration     : {feats[0]:>15,.0f} μs")
        print(f"  Fwd Packets       : {feats[1]:>15,.0f}")
        print(f"  Bwd Packets       : {feats[2]:>15,.0f}")
        print(f"  Flow Bytes/s      : {feats[7]:>15,.1f}")
        print(f"  Flow Packets/s    : {feats[8]:>15,.1f}")
        print(f"  SYN Flag Count    : {feats[15]:>15,.0f}")
        print(f"  ACK Flag Count    : {feats[16]:>15,.0f}")

        results = predict(models, feats)
        print_results(results, true_label=flow_data["label"])

        for r in results.values():
            if "error" not in r:
                total += 1
                expected = "ATTACK" if flow_data["label"] != "BENIGN" else "BENIGN"
                if r["binary_label"] == expected:
                    correct += 1

    print(f"\n{'='*65}")
    print(f"   DEMO SUMMARY: {correct}/{total} predictions correct")
    print(f"   Overall Accuracy: {correct/total:.1%}")
    print(f"{'='*65}\n")


def run_interactive(models):
    print("\n" + "="*65)
    print("INTERACTIVE MODE")
    print("  Enter 20 feature values for a network flow")
    print("  Press Enter to use default value shown in [brackets]")
    print("="*65 + "\n")

    defaults = EXAMPLE_FLOWS["Normal Web Browsing"]["features"]
    user_features = []

    for i, (fname, default) in enumerate(zip(FEATURE_NAMES, defaults)):
        try:
            val = input(f"  [{i+1:2d}] {fname:<30s} [{default}]: ").strip()
            user_features.append(float(val) if val else default)
        except ValueError:
            print(f"       Invalid input, using default: {default}")
            user_features.append(default)

    print("\n  Running prediction...")
    results = predict(models, user_features)
    print_results(results)


def run_csv(models, csv_path):
    """Predict on every row in a CSV file."""
    if not os.path.exists(csv_path):
        print(f"File not found: {csv_path}")
        return

    df = pd.read_csv(csv_path)
    print(f"\nLoaded {csv_path}: {df.shape[0]} rows, {df.shape[1]} columns")

    numeric_cols = df.select_dtypes(include=[np.number]).columns[:20].tolist()
    if len(numeric_cols) < 20:
        print(f"Only {len(numeric_cols)} numeric columns found (need 20)")
        numeric_cols += [numeric_cols[-1]] * (20 - len(numeric_cols))

    print(f"   Using features: {numeric_cols[:5]}... (and {len(numeric_cols)-5} more)\n")

    all_preds = []
    for idx, row in df.iterrows():
        features = row[numeric_cols].fillna(0).values[:20].tolist()
        results  = predict(models, features)

        first = next((r for r in results.values() if "error" not in r), None)
        if first:
            all_preds.append({
                "Row": idx,
                "Binary":      first["binary_label"],
                "Binary Conf": f"{first['binary_conf']:.1%}",
                "Attack Type": first["multi_label"],
                "Attack Conf": f"{first['multi_conf']:.1%}",
            })

    result_df = pd.DataFrame(all_preds)
    print(result_df.to_string(index=False))

    attack_count = sum(1 for p in all_preds if p["Binary"] == "ATTACK")
    print(f"\nSummary: {attack_count} attacks / {len(all_preds)} flows")

    out_path = csv_path.replace(".csv", "_predictions.csv")
    result_df.to_csv(out_path, index=False)
    print(f"Saved predictions to: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="IDS Prediction Tool")
    parser.add_argument("--interactive", action="store_true",
                        help="Enter custom feature values")
    parser.add_argument("--csv", type=str, default=None,
                        help="Path to CSV file to predict on")
    parser.add_argument("--model-dir", type=str, default="results/models",
                        help="Directory containing saved models")
    args = parser.parse_args()

    print("  Network Intrusion Detection System")
    print("  CS 484 — Ayush Rajnikant Bharatiya (A20640635)")

    print(f"\n Loading models from {args.model_dir}/ ...")
    models = load_all_models(args.model_dir)

    if not models:
        print("\n No models found!")
        print("   Please run: python main.py")
        print("   This will train and save all models first.\n")
        sys.exit(1)

    print(f"\n {len(models)} model(s) loaded successfully!\n")

    if args.csv:
        run_csv(models, args.csv)
    elif args.interactive:
        run_interactive(models)
    else:
        run_demo(models)


if __name__ == "__main__":
    main()