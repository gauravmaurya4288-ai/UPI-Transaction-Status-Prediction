import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# ------------------------------------------------------------
# Page Configuration
# ------------------------------------------------------------

st.set_page_config(
    page_title="UPI Fraud Detection",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ------------------------------------------------------------
# Custom CSS
# ------------------------------------------------------------

st.markdown("""
<style>

html, body, [class*="css"]{
    font-family: 'Segoe UI', sans-serif;
}

.main{
    background:#f8fafc;
}

.block-container{
    padding-top:2rem;
}

.title{
    font-size:42px;
    font-weight:bold;
    color:#0f172a;
    text-align:center;
}

.subtitle{
    text-align:center;
    color:#475569;
    font-size:18px;
    margin-bottom:25px;
}

.card{

    background:white;

    padding:20px;

    border-radius:15px;

    box-shadow:0px 2px 12px rgba(0,0,0,.08);

}

.stButton>button{

    width:100%;

    height:55px;

    border-radius:12px;

    background:#2563eb;

    color:white;

    font-size:18px;

    font-weight:bold;

}

.stButton>button:hover{

    background:#1d4ed8;

}

</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------
# Title
# ------------------------------------------------------------

st.markdown(
    "<div class='title'>💳 UPI Fraud Detection System</div>",
    unsafe_allow_html=True
)

st.markdown(
    "<div class='subtitle'>Predict UPI Transaction Status using Machine Learning Models</div>",
    unsafe_allow_html=True
)

st.write("")

# ------------------------------------------------------------
# Model Folder
# ------------------------------------------------------------

MODEL_DIR = "models"

if not os.path.exists(MODEL_DIR):
    st.error("❌ models folder not found.")
    st.stop()

# ------------------------------------------------------------
# Load Feature Columns
# ------------------------------------------------------------

feature_columns = joblib.load(
    os.path.join(MODEL_DIR, "feature_columns.pkl")
)

# ------------------------------------------------------------
# Load Scaler
# ------------------------------------------------------------

scaler = joblib.load(
    os.path.join(MODEL_DIR, "scaler.pkl")
)

# ------------------------------------------------------------
# Load Models Automatically
# ------------------------------------------------------------

models = {}

for file in os.listdir(MODEL_DIR):

    if file.endswith(".pkl"):

        if file in ["feature_columns.pkl", "scaler.pkl"]:
            continue

        model_name = (
            file.replace(".pkl", "")
                .replace("_", " ")
                .title()
        )

        models[model_name] = joblib.load(
            os.path.join(MODEL_DIR, file)
        )

if len(models) == 0:

    st.error("❌ No ML models found inside models folder.")

    st.stop()

# ------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------

st.sidebar.title("⚙ Model Settings")

selected_model = st.sidebar.selectbox(

    "Choose Machine Learning Model",

    list(models.keys())

)

model = models[selected_model]

st.sidebar.success(f"Current Model:\n\n{selected_model}")

st.sidebar.markdown("---")

st.sidebar.info("""

Available Models

• Decision Tree

• Random Forest

• KNN

• Naive Bayes

• Linear Discriminant Analysis

• Quadratic Discriminant Analysis

""")

# ============================================================
# Part 2 : User Input
# ============================================================

st.sidebar.header("📝 Transaction Details")

index = st.sidebar.number_input(
    "Index",
    min_value=0,
    value=1,
    step=1
)

transaction_amount = st.sidebar.number_input(
    "Transaction Amount (₹)",
    min_value=0.0,
    value=1000.0,
    step=100.0
)

balance_check_count = st.sidebar.number_input(
    "Balance Check Count",
    min_value=0,
    value=1,
    step=1
)

status_check_count = st.sidebar.number_input(
    "Status Check Count",
    min_value=0,
    value=1,
    step=1
)

account_view_count = st.sidebar.number_input(
    "Account View Count",
    min_value=0,
    value=1,
    step=1
)

api_response_time = st.sidebar.number_input(
    "API Response Time",
    min_value=0.0,
    value=1.25,
    step=0.05,
    format="%.2f"
)

server_load = st.sidebar.slider(
    "Server Load (%)",
    min_value=0.0,
    max_value=100.0,
    value=50.0,
    step=0.5
)

# ============================================================
# Create Input Dictionary
# ============================================================

input_dict = {
    "index": index,
    "transaction_amount": transaction_amount,
    "balance_check_count": balance_check_count,
    "status_check_count": status_check_count,
    "account_view_count": account_view_count,
    "api_response_time": api_response_time,
    "server_load": server_load
}

# ============================================================
# Create Input DataFrame
# ============================================================

input_data = pd.DataFrame([input_dict])

# Reorder columns exactly as used during training
input_data = input_data.reindex(columns=feature_columns)

# ============================================================
# Scale Input
# ============================================================

input_scaled = scaler.transform(input_data)

# ============================================================
# Display Input Summary
# ============================================================

st.markdown("## 📋 Transaction Summary")

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Transaction Amount",
        f"₹ {transaction_amount:,.2f}"
    )

    st.metric(
        "Balance Check Count",
        balance_check_count
    )

    st.metric(
        "Status Check Count",
        status_check_count
    )

with col2:

    st.metric(
        "Account View Count",
        account_view_count
    )

    st.metric(
        "API Response Time",
        f"{api_response_time:.2f} sec"
    )

    st.metric(
        "Server Load",
        f"{server_load:.1f}%"
    )

with st.expander("View Input Data"):

    st.dataframe(
        input_data,
        use_container_width=True
    )

st.markdown("---")

predict_button = st.button(
    "🚀 Predict Transaction Status",
    use_container_width=True
)

# ============================================================
# Part 3 : Prediction
# ============================================================

if predict_button:

    try:

        # Models that require scaled input
        scaled_models = [
            "Knn",
            "Linear Discriminant Analysis",
            "Quadratic Discriminant Analysis"
        ]

        if selected_model in scaled_models:
            prediction = model.predict(input_scaled)
        else:
            prediction = model.predict(input_data)

        result = prediction[0]

        st.markdown("---")
        st.subheader("🎯 Prediction Result")

        # ----------------------------
        # Prediction Display
        # ----------------------------

        if str(result).lower() == "success":

            st.success("✅ Transaction Status : SUCCESS")

        elif str(result).lower() == "failed":

            st.error("❌ Transaction Status : FAILED")

        elif str(result).lower() == "pending":

            st.warning("⏳ Transaction Status : PENDING")

        elif str(result).lower() == "cancelled":

            st.info("🚫 Transaction Status : CANCELLED")

        else:

            st.success(f"Prediction : {result}")

        # ----------------------------
        # Prediction Probability
        # ----------------------------

        if hasattr(model, "predict_proba"):

            if selected_model in scaled_models:
                probabilities = model.predict_proba(input_scaled)[0]
            else:
                probabilities = model.predict_proba(input_data)[0]

            probability_df = pd.DataFrame({

                "Transaction Status": model.classes_,
                "Probability (%)":
                np.round(probabilities * 100, 2)

            })

            st.markdown("### 📊 Prediction Probability")

            st.dataframe(
                probability_df,
                use_container_width=True
            )

            st.bar_chart(
                probability_df.set_index(
                    "Transaction Status"
                )
            )

            confidence = np.max(probabilities) * 100

            st.metric(
                "Prediction Confidence",
                f"{confidence:.2f}%"
            )

        else:

            st.info(
                "This model does not support probability prediction."
            )

    except Exception as e:

        st.error("Prediction Failed")

        st.exception(e)

# ============================================================
# Footer
# ============================================================

st.markdown("---")

st.markdown(
"""
<center>

### 💳 UPI Fraud Detection System

Machine Learning Models Used

🌳 Decision Tree

🌲 Random Forest

🤝 K-Nearest Neighbors

📊 Naive Bayes

📈 Linear Discriminant Analysis

📉 Quadratic Discriminant Analysis

Developed with ❤️ using Streamlit & Scikit-learn

</center>
""",
unsafe_allow_html=True
)

# ============================================================
# Part 4 : Dashboard Information
# ============================================================

st.markdown("---")

st.header("📈 Model Information")

col1, col2 = st.columns(2)

with col1:

    st.info(f"""
### Selected Model

**{selected_model}**

This model is currently being used to predict the
UPI Transaction Status.
""")

with col2:

    st.success(f"""
### Total Features

**{len(feature_columns)} Features**

All predictions are performed using the same
feature set used during training.
""")

# ============================================================
# Feature Details
# ============================================================

st.markdown("### 📋 Features Used")

feature_df = pd.DataFrame({
    "Feature Name": feature_columns
})

st.dataframe(
    feature_df,
    use_container_width=True,
    hide_index=True
)

# ============================================================
# Project Information
# ============================================================

st.markdown("---")

with st.expander("ℹ About This Project"):

    st.markdown("""
### UPI Fraud Detection using Machine Learning

This application predicts the status of a UPI transaction
using trained Machine Learning models.

### Models Used

- Decision Tree
- Random Forest
- K-Nearest Neighbors
- Naive Bayes
- Linear Discriminant Analysis
- Quadratic Discriminant Analysis

### Technologies

- Python
- Streamlit
- Scikit-learn
- Pandas
- NumPy
- Joblib

""")

# ============================================================
# Footer
# ============================================================

st.markdown("---")

st.caption(
    "UPI Fraud Detection System | Built with Streamlit & Scikit-learn"
)