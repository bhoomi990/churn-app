"""Streamlit app for an educational telecom customer churn model."""

from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


st.set_page_config(
    page_title="Telecom Churn Predictor",
    page_icon="📊",
    layout="wide",
)

DATA_FILE = Path(__file__).with_name("WA_Fn-UseC_-Telco-Customer-Churn.csv")
NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = [
    "Contract",
    "InternetService",
    "PaymentMethod",
    "PaperlessBilling",
    "TechSupport",
    "OnlineSecurity",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


@st.cache_resource
def train_model():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE.name}. "
            "Place the CSV in the same folder as app.py."
        )

    data = pd.read_csv(DATA_FILE)
    required = set(FEATURES + ["Churn"])
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")

    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
    data = data.dropna(subset=FEATURES + ["Churn"]).copy()
    X = data[FEATURES]
    y = data["Churn"].map({"No": 0, "Yes": 1})

    if y.isna().any():
        raise ValueError("Unexpected values found in the Churn target column.")

    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ],
        remainder="passthrough",
    )
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=12,
                    min_samples_leaf=2,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=42,
    )
    pipeline.fit(X_train, y_train)
    probabilities = pipeline.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities),
    }
    return pipeline, metrics


st.title("📊 Telecom Customer Churn Prediction")
st.write(
    "Estimate customer churn probability using a Random Forest model "
    "trained on the Telco Customer Churn dataset."
)
st.info(
    "Educational demonstration only. Predictions are estimates from this dataset "
    "and should not be used as the sole basis for real customer decisions."
)

try:
    model, metrics = train_model()
except (FileNotFoundError, ValueError) as error:
    st.error(str(error))
    st.stop()

st.subheader("Model evaluation")
metric_cols = st.columns(3)
metric_cols[0].metric("Test accuracy", f"{metrics['accuracy']:.1%}")
metric_cols[1].metric("Test F1-score", f"{metrics['f1']:.3f}")
metric_cols[2].metric("Test ROC-AUC", f"{metrics['roc_auc']:.3f}")
st.caption("Metrics are calculated on a held-out stratified test split (20%).")

st.subheader("Customer information")
with st.form("customer_details"):
    left, right = st.columns(2)

    with left:
        tenure = st.slider("Tenure (months)", min_value=0, max_value=72, value=12)
        monthly_charges = st.number_input(
            "Monthly charges", min_value=0.0, max_value=200.0, value=70.0, step=1.0
        )
        total_charges = st.number_input(
            "Total charges to date",
            min_value=0.0,
            max_value=10000.0,
            value=840.0,
            step=10.0,
            help="Enter the customer's actual accumulated charges, not tenure multiplied by monthly charges.",
        )
        contract = st.selectbox(
            "Contract", ["Month-to-month", "One year", "Two year"]
        )
        internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])

    with right:
        payment = st.selectbox(
            "Payment method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )
        paperless = st.selectbox("Paperless billing", ["Yes", "No"])
        tech_support = st.selectbox(
            "Tech support", ["Yes", "No", "No internet service"]
        )
        online_security = st.selectbox(
            "Online security", ["Yes", "No", "No internet service"]
        )

    submitted = st.form_submit_button("Predict churn risk", type="primary")

if submitted:
    customer = pd.DataFrame(
        [
            {
                "tenure": tenure,
                "MonthlyCharges": monthly_charges,
                "TotalCharges": total_charges,
                "Contract": contract,
                "InternetService": internet,
                "PaymentMethod": payment,
                "PaperlessBilling": paperless,
                "TechSupport": tech_support,
                "OnlineSecurity": online_security,
            }
        ]
    )
    churn_probability = model.predict_proba(customer)[0, 1]
    st.subheader("Prediction result")
    st.metric("Estimated churn probability", f"{churn_probability:.1%}")
    st.progress(float(churn_probability))

    if churn_probability >= 0.5:
        st.warning("The model places this customer in the higher-risk group.")
    else:
        st.success("The model places this customer in the lower-risk group.")
