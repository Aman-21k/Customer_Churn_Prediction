import streamlit as st
import pandas as pd
import joblib

# =============================
# Page Config
# =============================
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📉",
    layout="wide"
)

# =============================
# Load Model
# =============================
model = joblib.load("churn_model.pkl")
threshold = joblib.load("threshold.pkl")

# =============================
# Custom CSS (Professional Look)
# =============================
st.markdown("""
<style>
body {
    background-color: #f5f7fa;
}
.main {
    background-color: white;
    padding: 30px;
    border-radius: 15px;
}
h1 {
    color: #1f4aff;
}
h2 {
    color: #333333;
}
.stButton>button {
    background-color: #1f4aff;
    color: white;
    border-radius: 8px;
    padding: 10px 25px;
}
</style>
""", unsafe_allow_html=True)

# =============================
# Title
# =============================
st.title("📉 Customer Churn Prediction System")
st.markdown("### Predict whether a customer is likely to churn")

st.divider()

# =============================
# Input Form
# =============================
with st.form("customer_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        senior = st.selectbox("Senior Citizen", [0, 1])
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])
        tenure = st.number_input("Tenure (months)", 0, 72)

    with col2:
        phone = st.selectbox("Phone Service", ["Yes", "No"])
        multiple = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
        internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])

    with col3:
        monthly = st.number_input("Monthly Charges", 0.0, 200.0)
        total = st.number_input("Total Charges", 0.0, 10000.0)
        paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment = st.selectbox(
            "Payment Method",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
        )

    submit = st.form_submit_button("Predict Churn")

# =============================
# Prediction
# =============================
if submit:
    input_data = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple,
        "InternetService": internet,
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total
    }])

    prob = model.predict_proba(input_data)[0][1]

    st.divider()
    st.subheader("📊 Prediction Result")

    if prob >= threshold:
        st.error(f"⚠️ High Churn Risk ({prob:.2%})")
        st.markdown("**Action:** Offer retention discount or long-term contract.")
    else:
        st.success(f"✅ Low Churn Risk ({prob:.2%})")
        st.markdown("**Action:** Continue normal engagement.")

