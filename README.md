# 💳 Explainable Credit Card Fraud Detection Suite

An end-to-end, interactive Machine Learning web application that detects fraudulent credit card transactions using **XGBoost**, optimizes decision thresholds based on **financial loss**, explains every prediction with **SHAP**, and supports **Batch CSV Scanning** — deployed live on **Streamlit Community Cloud**.

---

## 🚀 Live Demo
👉 **[Open Live Fraud Detection Dashboard](https://fraud-detection-tt2zqhbgy3xyfsxv6uk6en.streamlit.app/)**

---

## 📊 Model Performance (Test Set: 56,962 Transactions | 98 Actual Frauds)

| Metric | Value | Why It Matters |
| :--- | :---: | :--- |
| **ROC-AUC** | `0.9771` | Strong overall separation between Fraud and Normal transactions |
| **PR-AUC** | `0.8528` | Primary metric for heavily imbalanced datasets (~0.17% fraud rate) |
| **Optimal Threshold** | `0.62` | Tuned via cost-based business logic instead of default `0.50` |
| **Default (0.50) Loss** | `₹85,400` | Estimated loss at `FN = ₹5,000` & `FP = ₹200` |
| **Tuned (0.62) Loss** | `₹79,600` | **₹5,800 net savings** on the test set alone |

---

## ✨ Key Features

### 1. 🔍 Single Transaction Analyzer
- Load any transaction by index, or use **🎲 Load Real Fraud / Normal** buttons for instant demos.
- Adjust the **Decision Threshold** slider and custom business costs (**Cost of Missed Fraud ₹** & **Cost of False Block ₹**) in real time.
- View **Portfolio Financial Impact** (Missed Frauds, False Blocks, Total Estimated Loss, and Net Savings vs Default `0.50`).
- **Live SHAP Explainability Bar Chart:** Shows the top 8 features pushing a specific transaction toward *Fraud* (red) or *Normal* (green).
- **Threshold vs Financial Loss Curve:** Visualizes how moving the threshold impacts overall financial loss.

### 2. 📂 Batch CSV Scanner
- Upload any transaction CSV file to score all rows at once.
- Automatically flags high-risk transactions above the chosen threshold and provides a one-click **`flagged_frauds.csv` download**.
- Includes a built-in **200-Row Sample CSV** generator for quick testing.

---

## 🛠️ Tech Stack
- **Language:** Python
- **Machine Learning:** XGBoost (`scale_pos_weight` for class imbalance), Scikit-learn (`RobustScaler`, Stratified Split)
- **Explainability:** SHAP (`TreeExplainer`)
- **Visualization:** Matplotlib
- **Web App & Deployment:** Streamlit Community Cloud
- **Dataset:** Kaggle Credit Card Fraud Detection (`284,807` transactions, `31` features)

---

## 📂 Repository Structure
```text
fraud-detection/
├── streamlit_app.py         # Main Streamlit web application (Tab 1 & Tab 2)
├── xgb_model.json           # Trained XGBoost classifier
├── dashboard_data.joblib    # Compressed test set & evaluation metadata
├── requirements.txt         # Python dependencies for deployment
└── README.md                # Project documentation
