import streamlit as st
import requests
import pandas as pd
import numpy as np
import time
from typing import List, Optional

# ---------------------------
# CONFIG
# ---------------------------
st.set_page_config(
    page_title="💳 Fraud Detection",
    layout="wide"
)

API_BASE_URL = "http://127.0.0.1:8000"

# ---------------------------
# SESSION INIT
# ---------------------------
if "features" not in st.session_state:
    st.session_state.features = [0.0] * 30

# ---------------------------
# API FUNCTIONS
# ---------------------------
def check_api_health():
    try:
        return requests.get(f"{API_BASE_URL}/health", timeout=3).status_code == 200
    except:
        return False


def make_prediction(features):
    try:
        response = requests.post(
            f"{API_BASE_URL}/predict",
            json={"features": features},
            timeout=10
        )
        return response.json() if response.status_code == 200 else None
    except:
        return None


# ---------------------------
# DATA HELPERS
# ---------------------------
def get_example_data():
    return [
        -1.35, -0.07, 2.53, 1.37, -0.33, 0.46, 0.23, 0.09, 0.36, 0.09,
        -0.55, -0.61, -0.99, -0.31, 1.46, -0.47, 0.20, 0.02, 0.40, 0.25,
        -0.01, 0.27, -0.11, 0.06, 0.12, -0.18, 0.13, -0.02, 150.0, 0.0
    ]


def generate_fraud_like():
    base = np.array(get_example_data())
    noise = np.random.normal(0, 2, 30)
    return (base + noise).tolist()


def generate_random():
    return np.random.normal(0, 1, 30).tolist()


# ---------------------------
# VALIDATION
# ---------------------------
def validate_input(features):
    if features is None or len(features) != 30:
        return False

    # check if all zeros
    if all(v == 0 for v in features):
        return False

    return True


# ---------------------------
# UI COMPONENTS
# ---------------------------
def simple_mode():
    st.subheader("⚡ Simple Mode (Recommended)")

    f = st.session_state.features

    amount = st.slider("Amount", 0.0, 5000.0, float(f[28]))
    time_val = st.slider("Time", 0.0, 200000.0, float(f[29]))

    features = f.copy()
    features[28] = amount
    features[29] = time_val

    return features


def advanced_mode():
    st.subheader("🧪 Advanced Mode (All Features)")

    cols = st.columns(3)
    features = []

    for i in range(30):
        col = cols[i % 3]

        with col:
            val = st.number_input(
                f"V{i+1}" if i < 28 else ("Amount" if i == 28 else "Time"),
                value=float(st.session_state.features[i]),
                key=f"f{i}"
            )
            features.append(val)

    return features


def display_result(result):
    if result["prediction"] == 1:
        st.error(f"🚨 FRAUD (Confidence: {result['confidence']:.2f})")
    else:
        st.success(f"✅ LEGITIMATE (Confidence: {result['confidence']:.2f})")

    col1, col2 = st.columns(2)
    col1.metric("Fraud Prob", f"{result['probability_fraud']:.2f}")
    col2.metric("Legit Prob", f"{result['probability_legitimate']:.2f}")


# ---------------------------
# MAIN
# ---------------------------
def main():
    st.title("💳 Credit Card Fraud Detection")

    # Sidebar
    with st.sidebar:
        st.header("Controls")

        api_ok = check_api_health()
        if api_ok:
            st.success("API Connected")
        else:
            st.error("API Not Running")

        st.markdown("---")

        if st.button("📋 Load Example"):
            st.session_state.features = get_example_data()
            st.rerun()

        if st.button("🚨 Fraud Example"):
            st.session_state.features = generate_fraud_like()
            st.rerun()

        if st.button("🎲 Random Data"):
            st.session_state.features = generate_random()
            st.rerun()

        if st.button("🔄 Reset"):
            st.session_state.features = [0.0] * 30
            st.rerun()

    # Mode selection
    mode = st.radio("Mode", ["Simple", "Advanced"])

    features = simple_mode() if mode == "Simple" else advanced_mode()

    # Predict button
    if st.button("🔮 Analyze", use_container_width=True):

        if not check_api_health():
            st.error("API not running")
            return

        if not validate_input(features):
            st.error("❌ Invalid input: Fill values or load example")
            return

        with st.spinner("Analyzing..."):
            time.sleep(0.5)
            result = make_prediction(features)

        if result:
            display_result(result)


if __name__ == "__main__":
    main()