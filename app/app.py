import streamlit as st
import pandas as pd
import pickle
import json
import os
from agent import run_churn_agent

st.set_page_config(page_title="AI Churn Retention Agent", page_icon="📉", layout="wide")
st.title("📉 AI User Churn Prediction & Autonomous Retention Agent")

@st.cache_resource
def load_artifacts():
    with open("notebooks/customer_churn_model.pkl", "rb") as f:
        model_data = pickle.load(f)
    with open("notebooks/encoders.pkl", "rb") as f:
        encoders = pickle.load(f)
    return model_data["model"], encoders

model, encoders = load_artifacts()

st.sidebar.header("Customer Profile")
customer_id = st.sidebar.text_input("Customer ID", "9237-HQITU")
customer_name = st.sidebar.text_input("Customer Name", "Rahul Verma")
tenure = st.sidebar.slider("Tenure (months)", 0, 72, 1)
monthly_charges = st.sidebar.slider("Monthly Charges ($)", 18.0, 120.0, 99.65)
contract = st.sidebar.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
internet_service = st.sidebar.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
payment_method = st.sidebar.selectbox(
    "Payment Method",
    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
)

input_data = {
    "gender": "Male", "SeniorCitizen": 1, "Partner": "No", "Dependents": "No",
    "tenure": tenure, "PhoneService": "Yes", "MultipleLines": "Yes",
    "InternetService": internet_service, "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
    "StreamingMovies": "Yes", "Contract": contract, "PaperlessBilling": "Yes",
    "PaymentMethod": payment_method, "MonthlyCharges": monthly_charges,
    "TotalCharges": round(tenure * monthly_charges, 2)
}

if st.button("Predict Churn & Run Autonomous Agent", type="primary"):
    df = pd.DataFrame([input_data])
    for col, encoder in encoders.items():
        df[col] = encoder.transform(df[col])

    prob = float(model.predict_proba(df)[0][1])
    st.metric("Predicted Churn Probability", f"{prob:.1%}")

    if prob >= 0.50:
        st.error("High Churn Risk! Triggering Autonomous Retention Agent...")
        if not os.environ.get("GOOGLE_API_KEY"):
            st.warning("Set GOOGLE_API_KEY in your environment/Streamlit secrets to run Gemini tools.")
        else:
            with st.spinner("Gemini is executing retention tools..."):
                run_churn_agent(customer_id, customer_name, input_data)
            st.success("Workflow complete! Check `outbox/` and `retention_tickets.json`.")
            if os.path.exists("retention_tickets.json"):
                with open("retention_tickets.json", "r") as f:
                    st.subheader("Latest Retention Tickets")
                    st.json(json.load(f)[-3:])
    else:
        st.success("Low Churn Risk. No retention action needed.")