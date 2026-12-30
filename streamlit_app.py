import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xgboost as xgb
import shap
import joblib
from sklearn.metrics import confusion_matrix, roc_auc_score, average_precision_score

st.set_page_config(page_title="Fraud Detection Dashboard", page_icon="💳", layout="wide")

@st.cache_resource
def load_assets():
    model = xgb.XGBClassifier()
    model.load_model("xgb_model.json")
    data = joblib.load("dashboard_data.joblib")
    explainer = shap.TreeExplainer(model)
    return model, data, explainer

model, data, explainer = load_assets()
X_test = data["X_test"]
y_test = data["y_test"]
y_prob = data["y_prob"]
best_thresh = float(data["best_thresh"])
feature_names = data["feature_names"]

fraud_indices = np.where(y_test == 1)[0]
normal_indices = np.where(y_test == 0)[0]
roc_score = round(roc_auc_score(y_test, y_prob), 4)
pr_score = round(average_precision_score(y_test, y_prob), 4)

st.title("💳 Explainable Credit Card Fraud Detection Suite")
st.caption("XGBoost + Cost-Based Threshold Tuning + SHAP Explainability + Batch CSV Scanner")

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("ROC-AUC", roc_score)
c2.metric("PR-AUC", pr_score)
c3.metric("Optimal Threshold", f"{best_thresh:.2f}")
c4.metric("Test Transactions", f"{len(X_test):,}")
c5.metric("Actual Frauds", len(fraud_indices))

tab1, tab2 = st.tabs(["🔍 Single Transaction Analyzer", "📂 Batch CSV Scanner"])

with tab1:
    left, right = st.columns([1, 2])
    with left:
        if "tx_idx" not in st.session_state:
            st.session_state.tx_idx = int(fraud_indices[0])
        b1, b2 = st.columns(2)
        if b1.button("🎲 Load Real Fraud", use_container_width=True):
            st.session_state.tx_idx = int(np.random.choice(fraud_indices))
        if b2.button("🎲 Load Real Normal", use_container_width=True):
            st.session_state.tx_idx = int(np.random.choice(normal_indices))

        idx = st.number_input("Transaction Index", 0, len(X_test)-1, key="tx_idx", step=1)
        custom_thresh = st.slider("Decision Threshold", 0.05, 0.95, round(best_thresh, 2), 0.01)
        cost_fn = st.number_input("Cost of 1 Missed Fraud (₹)", value=5000, step=500)
        cost_fp = st.number_input("Cost of 1 False Block (₹)", value=200, step=50)

    with right:
        sample = X_test.iloc[[int(idx)]]
        prob = float(model.predict_proba(sample)[0, 1])
        risk_pct = round(prob * 100, 2)
        actual = "🚨 Fraud (1)" if y_test[int(idx)] == 1 else "✅ Normal (0)"
        decision = "BLOCK" if prob >= custom_thresh else "APPROVE"

        m1, m2, m3 = st.columns(3)
        m1.metric("Fraud Risk Score", f"{risk_pct}%")
        m2.metric("Decision", decision)
        m3.metric("Ground Truth", actual)

        preds = (y_prob >= custom_thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
        total_loss = (fn * cost_fn) + (fp * cost_fp)
        preds_def = (y_prob >= 0.50).astype(int)
        _, fp_d, fn_d, _ = confusion_matrix(y_test, preds_def).ravel()
        default_loss = (fn_d * cost_fn) + (fp_d * cost_fp)
        savings = default_loss - total_loss

        st.info(f"**Portfolio Impact:** Missed Frauds (FN): **{fn}** | False Blocks (FP): **{fp}** | Estimated Loss: **₹{total_loss:,}** (Default 0.50: ₹{default_loss:,}) | **Net Savings: ₹{savings:,}**")

        p1, p2 = st.columns(2)
        with p1:
            shap_single = explainer.shap_values(sample)[0]
            top_idx = np.argsort(np.abs(shap_single))[-8:]
            fig1, ax1 = plt.subplots(figsize=(5.5, 3.6))
            colors = ['#e74c3c' if shap_single[i] > 0 else '#2ecc71' for i in top_idx]
            ax1.barh([feature_names[i] for i in top_idx], [shap_single[i] for i in top_idx], color=colors)
            ax1.axvline(0, color='black', linewidth=0.8)
            ax1.set_title(f"Top 8 SHAP Drivers (Index #{idx})", fontsize=10, fontweight='bold')
            ax1.set_xlabel("Red = Increases Risk | Green = Reduces Risk", fontsize=8)
            plt.tight_layout()
            st.pyplot(fig1)

        with p2:
            t_range = np.linspace(0.05, 0.95, 50)
            losses = [((confusion_matrix(y_test, (y_prob >= t).astype(int)).ravel()[2] * cost_fn) +
                       (confusion_matrix(y_test, (y_prob >= t).astype(int)).ravel()[1] * cost_fp)) for t in t_range]
            fig2, ax2 = plt.subplots(figsize=(5.5, 3.6))
            ax2.plot(t_range, losses, color='#2980b9', linewidth=2, label='Estimated Loss (₹)')
            ax2.scatter([custom_threshold], [total_loss], color='#e74c3c', s=90, zorder=5, label=f'Selected ({custom_threshold:.2f})')
            ax2.axvline(custom_threshold, color='#e74c3c', linestyle='--', alpha=0.6)
            ax2.set_title("Threshold vs Financial Loss Curve", fontsize=10, fontweight='bold')
            ax2.set_xlabel("Decision Threshold")
            ax2.set_ylabel("Total Loss (₹)")
            ax2.legend(fontsize=8)
            ax2.grid(True, alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig2)

with tab2:
    st.write("Upload any transaction CSV to scan all rows at once and download only **Flagged High-Risk Frauds**.")
    sample_csv = X_test.sample(200, random_state=42).to_csv(index=False).encode('utf-8')
    st.download_button("⬇️ Download 200-Row Sample CSV (for Demo)", sample_csv, "sample_test_transactions.csv", "text/csv")

    uploaded_file = st.file_uploader("Upload Transactions CSV", type=["csv"])
    batch_thresh = st.slider("Batch Fraud Threshold", 0.05, 0.95, round(best_thresh, 2), 0.01)

    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        d = batch_df.copy()
        if 'Amount' in d.columns and 'scaled_amount' not in d.columns:
            d['scaled_amount'] = (d['Amount'] - d['Amount'].median()) / (d['Amount'].quantile(0.75) - d['Amount'].quantile(0.25) + 1e-6)
        if 'Time' in d.columns and 'scaled_time' not in d.columns:
            d['scaled_time'] = (d['Time'] - d['Time'].median()) / (d['Time'].quantile(0.75) - d['Time'].quantile(0.25) + 1e-6)
        missing = [c for c in feature_names if c not in d.columns]
        if missing:
            st.error(f"Missing columns in CSV: {missing[:5]}...")
        else:
            probs = model.predict_proba(d[feature_names])[:, 1]
            batch_df['Fraud_Risk_%'] = np.round(probs * 100, 2)
            batch_df['Predicted_Status'] = np.where(probs >= batch_thresh, 'FRAUD', 'NORMAL')
            flagged = batch_df[batch_df['Predicted_Status'] == 'FRAUD'].sort_values(by='Fraud_Risk_%', ascending=False)
            st.success(f"Scan Complete! Total Scanned: **{len(batch_df):,}** | Flagged Frauds: **{len(flagged):,}** ({round(len(flagged)/len(batch_df)*100, 2)}%)")
            st.dataframe(flagged.head(10))
            st.download_button("⬇️ Download All Flagged Frauds CSV", flagged.to_csv(index=False).encode('utf-8'), "flagged_frauds.csv", "text/csv")
