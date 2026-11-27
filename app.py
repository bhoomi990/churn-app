import glob
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

st.set_page_config(page_title="Churn Predictor", page_icon="📉")
st.title("📉 Customer Churn Prediction System")
st.caption("Telco Customer Churn dataset | Random Forest")

NUM = ["tenure", "MonthlyCharges", "TotalCharges"]
CAT = ["Contract", "InternetService", "PaymentMethod",
       "PaperlessBilling", "TechSupport", "OnlineSecurity"]


@st.cache_resource
def train_model():
    files = glob.glob("*Churn*.csv")
    if not files:
        st.error("CSV file nahi mili. Telco churn CSV isi folder mein rakho.")
        st.stop()
    df = pd.read_csv(files[0])
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna(subset=["TotalCharges"])
    y = (df["Churn"] == "Yes").astype(int)
    X = df[NUM + CAT]
    pre = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore"), CAT)],
        remainder="passthrough")
    model = Pipeline([
        ("pre", pre),
        ("rf", RandomForestClassifier(
            n_estimators=150, max_depth=12, class_weight="balanced",
            random_state=42, n_jobs=-1))])
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    model.fit(Xtr, ytr)
    return model, model.score(Xte, yte)


model, acc = train_model()
st.sidebar.metric("Model test accuracy", f"{acc:.1%}")

c1, c2 = st.columns(2)
with c1:
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    monthly = st.number_input("Monthly Charges", 0.0, 200.0, 70.0)
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
with c2:
    payment = st.selectbox("Payment Method", [
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)"])
    paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
    tech = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
    security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])

if st.button("Predict"):
    row = pd.DataFrame([{
        "tenure": tenure, "MonthlyCharges": monthly,
        "TotalCharges": tenure * monthly,
        "Contract": contract, "InternetService": internet,
        "PaymentMethod": payment, "PaperlessBilling": paperless,
        "TechSupport": tech, "OnlineSecurity": security}])
    p = model.predict_proba(row)[0][1]
    st.metric("Churn Probability", f"{p:.1%}")
    if p >= 0.5:
        st.error("⚠️ High risk: customer churn kar sakta hai")
    else:
        st.success("✅ Low risk: customer ruk sakta hai")
