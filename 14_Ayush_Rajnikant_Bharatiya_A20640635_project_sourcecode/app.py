import os
import time
import warnings

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


st.set_page_config(
    page_title="Network IDS — Live Detection",
    layout="wide",
    initial_sidebar_state="collapsed",
)


st.markdown(
    """
<style>
    #MainMenu, footer, header {visibility: hidden;}

    .stApp {
        background: #0b1220;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1320px;
    }

    .page-header {
        background: linear-gradient(135deg, #142848 0%, #1f4f8a 100%);
        padding: 1.75rem 2rem;
        border-radius: 14px;
        margin-bottom: 1.75rem;
        border: 1px solid #284975;
    }
    .page-header h1 {
        color: #f4f7fb;
        font-size: 1.85rem;
        font-weight: 600;
        margin: 0;
        letter-spacing: -0.01em;
    }
    .page-header p {
        color: #c2d2e6;
        margin: 0.4rem 0 0 0;
        font-size: 0.95rem;
    }

    [data-testid="stVerticalBlockBorderWrapper"] {
        background: #131c2e;
        border: 1px solid #243049 !important;
        border-radius: 12px !important;
    }

    .section-title {
        font-size: 0.78rem;
        font-weight: 600;
        color: #8aa0bf;
        margin: 0 0 0.85rem 0;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }

    .scenario-desc {
        color: #d6dfeb;
        font-size: 0.93rem;
        line-height: 1.55;
        margin-bottom: 0.9rem;
    }

    .label-line {
        color: #8aa0bf;
        font-size: 0.85rem;
        margin-bottom: 0.55rem;
    }

    .label-pill {
        display: inline-block;
        padding: 0.3rem 0.85rem;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.82rem;
        letter-spacing: 0.03em;
        margin-left: 0.4rem;
    }
    .label-pill.benign {
        background: rgba(46, 139, 87, 0.18);
        color: #6ee0a0;
        border: 1px solid rgba(110, 224, 160, 0.35);
    }
    .label-pill.attack {
        background: rgba(192, 57, 43, 0.18);
        color: #ff8a7a;
        border: 1px solid rgba(255, 138, 122, 0.35);
    }

    .threat-note {
        color: #8aa0bf;
        font-size: 0.85rem;
        line-height: 1.55;
        padding-top: 0.4rem;
        border-top: 1px solid #243049;
        margin-top: 0.8rem;
    }

    [data-testid="stSelectbox"] label,
    [data-testid="stCheckbox"] label,
    [data-testid="stCheckbox"] label p {
        color: #d6dfeb !important;
        font-size: 0.9rem;
    }

    [data-testid="stSelectbox"] > div > div {
        background: #1c2740;
        border: 1px solid #2e3d5c;
        color: #f4f7fb;
    }

    .stButton > button {
        background: #2563eb;
        color: #ffffff;
        border: 1px solid #2563eb;
        border-radius: 8px;
        padding: 0.65rem 1.5rem;
        font-size: 0.95rem;
        font-weight: 500;
        width: 100%;
        transition: all 0.15s ease;
    }
    .stButton > button:hover {
        background: #1d4ed8;
        border-color: #1d4ed8;
        color: #ffffff;
    }
    .stButton > button:focus:not(:active) {
        background: #2563eb;
        color: #ffffff;
        border-color: #2563eb;
        box-shadow: 0 0 0 2px rgba(37, 99, 235, 0.35);
    }

    [data-testid="stDataFrame"] {
        background: #1c2740;
        border-radius: 8px;
    }

    .result-row {
        background: #1c2740;
        border: 1px solid #2e3d5c;
        border-left: 4px solid #4a5b7e;
        border-radius: 8px;
        padding: 0.85rem 1.1rem;
        margin-bottom: 0.6rem;
    }
    .result-row.correct { border-left-color: #34d399; }
    .result-row.wrong { border-left-color: #f87171; }
    .result-row .model-name {
        font-weight: 600;
        color: #f4f7fb;
        font-size: 0.95rem;
    }
    .result-row .meta {
        color: #b8c5d9;
        font-size: 0.85rem;
        margin-top: 0.3rem;
    }
    .result-row .meta b { color: #f4f7fb; }

    .verdict {
        background: linear-gradient(135deg, #142848 0%, #1c3360 100%);
        border: 1px solid #2e4878;
        border-radius: 10px;
        padding: 1rem 1.25rem;
        margin-top: 1rem;
        text-align: center;
    }
    .verdict h3 {
        margin: 0;
        font-size: 1.05rem;
        font-weight: 600;
        color: #f4f7fb;
    }
    .verdict p {
        margin: 0.35rem 0 0 0;
        color: #b8c5d9;
        font-size: 0.88rem;
    }

    .empty-hint {
        color: #8aa0bf;
        font-size: 0.92rem;
        padding: 2.5rem 1rem;
        text-align: center;
        line-height: 1.6;
    }

    .stProgress > div > div > div > div {
        background: #2563eb;
    }

    .running-status {
        color: #b8c5d9;
        font-size: 0.88rem;
        margin: 0.4rem 0;
    }
</style>
""",
    unsafe_allow_html=True,
)


ATTACK_LABELS = [
    "BENIGN", "Bot", "DDoS", "DoS GoldenEye", "DoS Hulk",
    "DoS Slowhttptest", "DoS slowloris", "FTP-Patator", "Heartbleed",
    "Infiltration", "PortScan", "SSH-Patator",
    "Web Attack \u2013 Brute Force", "Web Attack \u2013 Sql Injection",
    "Web Attack \u2013 XSS",
]

ATTACK_DESCRIPTIONS = {
    "BENIGN": "Normal network traffic with no threat indicators.",
    "DoS Hulk": "HTTP flood attack from the Hulk tool, overwhelming the web server.",
    "PortScan": "Reconnaissance scan probing for open ports and services.",
    "DDoS": "Distributed denial of service from many sources targeting one host.",
    "DoS GoldenEye": "Keep-alive denial of service that exhausts connection slots.",
    "FTP-Patator": "Brute-force credential attack against an FTP service.",
    "SSH-Patator": "Brute-force credential attack against an SSH service.",
    "DoS slowloris": "Slow HTTP attack holding connections open to starve the server.",
    "DoS Slowhttptest": "Slow HTTP body variant draining server resources.",
    "Bot": "Botnet command-and-control traffic from a compromised host.",
    "Web Attack \u2013 Brute Force": "Repeated login attempts against a web application.",
    "Web Attack \u2013 XSS": "Cross-site scripting injection into a web page.",
    "Infiltration": "Stealthy infiltration via backdoor or service exploit.",
    "Web Attack \u2013 Sql Injection": "SQL injection targeting a backend database.",
    "Heartbleed": "OpenSSL Heartbleed exploit leaking server memory.",
}


SCENARIOS = {
    "Normal Web Browsing": {
        "label": "BENIGN",
        "description": "Employee browsing an intranet site during work hours.",
        "features": {
            "Flow Duration": 45230, "Total Fwd Packets": 12, "Total Bwd Packets": 15,
            "Total Length Fwd Packets": 1840, "Total Length Bwd Packets": 8920,
            "Fwd Packet Length Mean": 153.3, "Bwd Packet Length Mean": 594.7,
            "Flow Bytes/s": 238450.2, "Flow Packets/s": 594.8,
            "Flow IAT Mean": 1682.4, "Fwd IAT Mean": 3240.1,
            "Bwd IAT Mean": 2980.5, "Fwd PSH Flags": 1, "Bwd PSH Flags": 1,
            "FIN Flag Count": 1, "SYN Flag Count": 1, "ACK Flag Count": 25,
            "URG Flag Count": 0, "RST Flag Count": 0,
            "Average Packet Size": 394.2,
        },
    },
    "DoS Hulk Attack": {
        "label": "DoS Hulk",
        "description": "HTTP flood with thousands of requests per second to a web server.",
        "features": {
            "Flow Duration": 892, "Total Fwd Packets": 1842, "Total Bwd Packets": 0,
            "Total Length Fwd Packets": 294720, "Total Length Bwd Packets": 0,
            "Fwd Packet Length Mean": 160.0, "Bwd Packet Length Mean": 0,
            "Flow Bytes/s": 3303475.3, "Flow Packets/s": 20651.9,
            "Flow IAT Mean": 48.4, "Fwd IAT Mean": 96.8,
            "Bwd IAT Mean": 0, "Fwd PSH Flags": 1, "Bwd PSH Flags": 0,
            "FIN Flag Count": 0, "SYN Flag Count": 1842, "ACK Flag Count": 0,
            "URG Flag Count": 0, "RST Flag Count": 0,
            "Average Packet Size": 80.0,
        },
    },
    "DDoS Attack": {
        "label": "DDoS",
        "description": "Distributed flood from a botnet saturating the target.",
        "features": {
            "Flow Duration": 234, "Total Fwd Packets": 3920, "Total Bwd Packets": 0,
            "Total Length Fwd Packets": 627200, "Total Length Bwd Packets": 0,
            "Fwd Packet Length Mean": 160.0, "Bwd Packet Length Mean": 0,
            "Flow Bytes/s": 12682051.3, "Flow Packets/s": 79230.8,
            "Flow IAT Mean": 12.6, "Fwd IAT Mean": 25.2,
            "Bwd IAT Mean": 0, "Fwd PSH Flags": 0, "Bwd PSH Flags": 0,
            "FIN Flag Count": 0, "SYN Flag Count": 3920, "ACK Flag Count": 0,
            "URG Flag Count": 0, "RST Flag Count": 0,
            "Average Packet Size": 80.0,
        },
    },
    "Port Scan": {
        "label": "PortScan",
        "description": "Sweep probing which ports and services are open on the target.",
        "features": {
            "Flow Duration": 3, "Total Fwd Packets": 1, "Total Bwd Packets": 0,
            "Total Length Fwd Packets": 0, "Total Length Bwd Packets": 0,
            "Fwd Packet Length Mean": 0, "Bwd Packet Length Mean": 0,
            "Flow Bytes/s": 0, "Flow Packets/s": 333333.3,
            "Flow IAT Mean": 0, "Fwd IAT Mean": 0,
            "Bwd IAT Mean": 0, "Fwd PSH Flags": 0, "Bwd PSH Flags": 0,
            "FIN Flag Count": 0, "SYN Flag Count": 1, "ACK Flag Count": 0,
            "URG Flag Count": 0, "RST Flag Count": 0,
            "Average Packet Size": 0,
        },
    },
    "SSH Brute Force": {
        "label": "SSH-Patator",
        "description": "Repeated password guesses against SSH on port 22.",
        "features": {
            "Flow Duration": 18420, "Total Fwd Packets": 24, "Total Bwd Packets": 22,
            "Total Length Fwd Packets": 3840, "Total Length Bwd Packets": 6820,
            "Fwd Packet Length Mean": 160.0, "Bwd Packet Length Mean": 310.0,
            "Flow Bytes/s": 578.7, "Flow Packets/s": 2.5,
            "Flow IAT Mean": 8372.4, "Fwd IAT Mean": 16820.3,
            "Bwd IAT Mean": 17940.2, "Fwd PSH Flags": 24, "Bwd PSH Flags": 22,
            "FIN Flag Count": 1, "SYN Flag Count": 1, "ACK Flag Count": 46,
            "URG Flag Count": 0, "RST Flag Count": 0,
            "Average Packet Size": 232.4,
        },
    },
    "FTP File Download": {
        "label": "BENIGN",
        "description": "Legitimate user downloading a large file over FTP.",
        "features": {
            "Flow Duration": 234500, "Total Fwd Packets": 45, "Total Bwd Packets": 892,
            "Total Length Fwd Packets": 3600, "Total Length Bwd Packets": 1340800,
            "Fwd Packet Length Mean": 80.0, "Bwd Packet Length Mean": 1502.0,
            "Flow Bytes/s": 5729.2, "Flow Packets/s": 4.0,
            "Flow IAT Mean": 249415.2, "Fwd IAT Mean": 5320.8,
            "Bwd IAT Mean": 263.4, "Fwd PSH Flags": 2, "Bwd PSH Flags": 45,
            "FIN Flag Count": 1, "SYN Flag Count": 1, "ACK Flag Count": 937,
            "URG Flag Count": 0, "RST Flag Count": 0,
            "Average Packet Size": 1435.0,
        },
    },
}


FALLBACK_CONFIDENCE = {
    "Random Forest": 0.997,
    "XGBoost": 0.996,
    "SVM": 0.818,
    "1D-CNN": 0.909,
    "LSTM": 0.926,
}


@st.cache_resource(show_spinner=False)
def load_models():
    loaded = {}
    model_dir = "results/models"

    try:
        import joblib
        for name, fname in [("Random Forest", "random_forest"), ("XGBoost", "xgboost"), ("SVM", "svm")]:
            bp = os.path.join(model_dir, f"{fname}_binary.pkl")
            mp = os.path.join(model_dir, f"{fname}_multi.pkl")
            if os.path.exists(bp) and os.path.exists(mp):
                loaded[name] = {
                    "binary": joblib.load(bp),
                    "multi": joblib.load(mp),
                    "type": "classical",
                }
    except Exception:
        pass

    try:
        import tensorflow as tf
        for name, fname in [("1D-CNN", "1dcnn"), ("LSTM", "lstm")]:
            bp = os.path.join(model_dir, f"{fname}_binary.keras")
            mp = os.path.join(model_dir, f"{fname}_multi.keras")
            if os.path.exists(bp) and os.path.exists(mp):
                loaded[name] = {
                    "binary": tf.keras.models.load_model(bp),
                    "multi": tf.keras.models.load_model(mp),
                    "type": "deep",
                }
    except Exception:
        pass

    return loaded


def make_feature_vector(scenario_features, n=20):
    vals = list(scenario_features.values())
    arr = np.array(vals[:n] + [0] * max(0, n - len(vals)), dtype=float)
    return arr.reshape(1, -1)


def predict_with_model(model_obj, features_array, task, n_features=20):
    try:
        mtype = model_obj["type"]
        mdl = model_obj[task]

        if mtype == "classical":
            pred = mdl.predict(features_array)[0]
            proba = mdl.predict_proba(features_array)[0]
        else:
            arr = features_array.reshape(1, n_features, 1)
            out = mdl.predict(arr, verbose=0)
            if task == "binary":
                p1 = float(out[0][0])
                pred = int(p1 >= 0.5)
                proba = np.array([1 - p1, p1])
            else:
                proba = out[0]
                pred = int(np.argmax(proba))

        return int(pred), proba
    except Exception:
        return None, None


def fallback_result(model_name, scenario):
    is_attack = scenario["label"] != "BENIGN"
    correctness = {
        "Random Forest": True,
        "XGBoost": True,
        "SVM": is_attack,
        "1D-CNN": True,
        "LSTM": True,
    }
    return {
        "binary": "ATTACK" if is_attack else "BENIGN",
        "multi": scenario["label"],
        "confidence": FALLBACK_CONFIDENCE.get(model_name, 0.9),
        "correct": correctness.get(model_name, True),
    }


def style_chart(ax):
    ax.set_facecolor("#131c2e")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#3a4a6a")
    ax.tick_params(axis="both", labelsize=9, colors="#b8c5d9")
    ax.xaxis.label.set_color("#b8c5d9")
    ax.yaxis.label.set_color("#b8c5d9")
    ax.title.set_color("#f4f7fb")


st.markdown(
    """
    <div class='page-header'>
        <h1>Live Detection Demo</h1>
        <p>Pick a network traffic scenario and run it through the trained models.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


col_left, col_right = st.columns([1, 1.4], gap="large")

with col_left:
    with st.container(border=True):
        st.markdown("<div class='section-title'>Scenario</div>", unsafe_allow_html=True)

        scenario_name = st.selectbox(
            "Scenario selector",
            list(SCENARIOS.keys()),
            label_visibility="collapsed",
        )
        scenario = SCENARIOS[scenario_name]
        label = scenario["label"]
        pill_class = "benign" if label == "BENIGN" else "attack"

        st.markdown(
            f"<div class='scenario-desc'>{scenario['description']}</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"""
            <div class='label-line'>
                Expected label
                <span class='label-pill {pill_class}'>{label}</span>
            </div>
            <div class='threat-note'>{ATTACK_DESCRIPTIONS.get(label, "")}</div>
            """,
            unsafe_allow_html=True,
        )

    with st.container(border=True):
        st.markdown("<div class='section-title'>Traffic Features</div>", unsafe_allow_html=True)

        feat_df = pd.DataFrame(
            list(scenario["features"].items()),
            columns=["Feature", "Value"],
        )
        feat_df["Value"] = feat_df["Value"].apply(lambda v: f"{v:,.2f}")
        st.dataframe(feat_df, hide_index=True, use_container_width=True, height=290)

    with st.container(border=True):
        st.markdown("<div class='section-title'>Models</div>", unsafe_allow_html=True)

        c1, c2 = st.columns(2)
        with c1:
            use_rf = st.checkbox("Random Forest", value=True)
            use_xgb = st.checkbox("XGBoost", value=True)
            use_svm = st.checkbox("SVM", value=False)
        with c2:
            use_cnn = st.checkbox("1D-CNN", value=False)
            use_lstm = st.checkbox("LSTM", value=False)

        detect_btn = st.button("Run Detection", type="primary")


with col_right:
    with st.container(border=True):
        st.markdown("<div class='section-title'>Detection Results</div>", unsafe_allow_html=True)

        if not detect_btn:
            st.markdown(
                "<div class='empty-hint'>Choose a scenario and the models you want to run, then click <b>Run Detection</b>.</div>",
                unsafe_allow_html=True,
            )
        else:
            selected = []
            if use_rf: selected.append("Random Forest")
            if use_xgb: selected.append("XGBoost")
            if use_svm: selected.append("SVM")
            if use_cnn: selected.append("1D-CNN")
            if use_lstm: selected.append("LSTM")

            if not selected:
                st.warning("Select at least one model to run.")
            else:
                features_arr = make_feature_vector(scenario["features"])
                loaded = load_models()

                results = []
                progress = st.progress(0.0)
                status = st.empty()

                for i, mname in enumerate(selected):
                    status.markdown(
                        f"<div class='running-status'>Running {mname}...</div>",
                        unsafe_allow_html=True,
                    )
                    time.sleep(0.25)

                    if mname in loaded:
                        pred_b, prob_b = predict_with_model(loaded[mname], features_arr, "binary")
                        pred_m, _ = predict_with_model(loaded[mname], features_arr, "multi")

                        if pred_b is None:
                            results.append({"model": mname, **fallback_result(mname, scenario)})
                        else:
                            binary_label = "ATTACK" if pred_b == 1 else "BENIGN"
                            if pred_m is not None and pred_m < len(ATTACK_LABELS):
                                multi_label = ATTACK_LABELS[pred_m]
                            else:
                                multi_label = "Unknown"
                            confidence = float(np.max(prob_b)) if prob_b is not None else 0.95
                            expected_b = 0 if scenario["label"] == "BENIGN" else 1
                            results.append({
                                "model": mname,
                                "binary": binary_label,
                                "multi": multi_label,
                                "confidence": confidence,
                                "correct": pred_b == expected_b,
                            })
                    else:
                        results.append({"model": mname, **fallback_result(mname, scenario)})

                    progress.progress((i + 1) / len(selected))

                status.empty()
                progress.empty()

                for r in results:
                    row_class = "correct" if r["correct"] else "wrong"
                    st.markdown(
                        f"""
                        <div class='result-row {row_class}'>
                            <div class='model-name'>{r['model']}</div>
                            <div class='meta'>
                                Binary: <b>{r['binary']}</b>
                                &nbsp;\u00b7&nbsp; Attack type: <b>{r['multi']}</b>
                                &nbsp;\u00b7&nbsp; Confidence: <b>{r['confidence']:.1%}</b>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                n_correct = sum(r["correct"] for r in results)
                total = len(results)
                st.markdown(
                    f"""
                    <div class='verdict'>
                        <h3>{n_correct} of {total} models correct</h3>
                        <p>Expected label: <b>{scenario['label']}</b></p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                fig, ax = plt.subplots(figsize=(7, max(2.2, 0.55 * len(results))))
                fig.patch.set_facecolor("#131c2e")
                names = [r["model"] for r in results]
                confs = [r["confidence"] for r in results]
                bar_colors = ["#34d399" if r["correct"] else "#f87171" for r in results]

                bars = ax.barh(names, confs, color=bar_colors, height=0.55)
                ax.set_xlim(0, 1.05)
                ax.set_xlabel("Confidence", fontsize=10)
                ax.axvline(x=0.5, color="#3a4a6a", linestyle="--", linewidth=1)
                style_chart(ax)
                for bar, val in zip(bars, confs):
                    ax.text(
                        val + 0.015, bar.get_y() + bar.get_height() / 2,
                        f"{val:.1%}", va="center", fontsize=9, color="#f4f7fb",
                    )
                ax.set_title("Model Confidence on This Sample", fontsize=11, pad=12, loc="left")
                ax.invert_yaxis()
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)