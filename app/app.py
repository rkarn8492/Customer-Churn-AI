from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉")

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "churn_model.joblib"
THRESHOLD = 0.50  # chosen via cross-validation (see notebooks/02_modeling.ipynb)
NUM_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


# --- explanation helpers (Logistic Regression: contribution = scaled value x coefficient) ---
def explain(model, row: dict, top_n: int = 6) -> pd.DataFrame:
    """Per-feature contribution to the churn log-odds for one customer.

    Positive = pushes churn risk up, negative = pushes it down. The three numeric
    columns are strongly correlated, so they are combined into one line.
    """
    prep, clf = model.named_steps["prep"], model.named_steps["model"]
    names = prep.get_feature_names_out()
    x = prep.transform(pd.DataFrame([row]))
    x = x.toarray() if hasattr(x, "toarray") else np.asarray(x)
    contrib = pd.Series(x[0] * clf.coef_[0], index=names)

    rows = []
    num_total = sum(contrib[f"num__{c}"] for c in NUM_COLS)
    rows.append((f"Tenure & charges ({row['tenure']} mo, ${row['MonthlyCharges']:.0f}/mo)", num_total))
    for col, value in row.items():
        if col in NUM_COLS:
            continue
        prefix = f"cat__{col}_"
        total = contrib[[n for n in names if n.startswith(prefix)]].sum()
        rows.append((f"{col}: {value}", total))

    out = pd.DataFrame(rows, columns=["factor", "effect"])
    out = out.reindex(out["effect"].abs().sort_values(ascending=False).index)
    return out.head(top_n).reset_index(drop=True)


model = load_model()

st.title("Customer Churn Predictor")
st.write("Enter a customer's details to estimate how likely they are to churn.")

st.subheader("Customer profile")
c1, c2 = st.columns(2)
gender = c1.selectbox("Gender", ["Female", "Male"])
senior = c1.selectbox("Senior citizen", ["No", "Yes"])
partner = c2.selectbox("Has partner", ["No", "Yes"])
dependents = c2.selectbox("Has dependents", ["No", "Yes"])

st.subheader("Account")
c1, c2 = st.columns(2)
tenure = c1.slider("Tenure (months)", 1, 72, 12)  # training data has no tenure-0 customers
monthly = c1.number_input("Monthly charges", 18.0, 120.0, 70.0, step=0.5)
contract = c2.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
paperless = c2.selectbox("Paperless billing", ["Yes", "No"])
payment = st.selectbox(
    "Payment method",
    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
)

st.subheader("Services")
c1, c2 = st.columns(2)
phone = c1.selectbox("Phone service", ["Yes", "No"])
internet = c2.selectbox("Internet service", ["Fiber optic", "DSL", "No"])

if phone == "Yes":
    multiple = c1.selectbox("Multiple lines", ["No", "Yes"])
else:
    multiple = "No phone service"

extra_names = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
               "TechSupport", "StreamingTV", "StreamingMovies"]
if internet == "No":
    extras = {name: "No internet service" for name in extra_names}
else:
    extras = {}
    cols = st.columns(3)
    for i, name in enumerate(extra_names):
        extras[name] = cols[i % 3].selectbox(name, ["No", "Yes"], key=name)

row = {
    "gender": gender,
    "SeniorCitizen": 1 if senior == "Yes" else 0,
    "Partner": partner,
    "Dependents": dependents,
    "tenure": tenure,
    "PhoneService": phone,
    "MultipleLines": multiple,
    "InternetService": internet,
    **extras,
    "Contract": contract,
    "PaperlessBilling": paperless,
    "PaymentMethod": payment,
    "MonthlyCharges": monthly,
    "TotalCharges": monthly * tenure,
}

if st.button("Predict churn risk"):
    prob = model.predict_proba(pd.DataFrame([row]))[0, 1]
    st.metric("Churn risk score", f"{prob:.1%}")
    st.progress(float(prob))
    if prob >= THRESHOLD:
        st.error("High risk: this customer is likely to churn. Consider a retention offer.")
    elif prob >= 0.3:
        st.warning("Medium risk: worth monitoring.")
    else:
        st.success("Low risk: this customer is likely to stay.")

    st.subheader("Why this prediction?")
    exp = explain(model, row)
    st.bar_chart(exp.set_index("factor")["effect"], horizontal=True)
    st.caption(
        "Bars to the right push churn risk up; bars to the left push it down. "
        "Effects are in log-odds units from the model, so compare their sizes rather "
        "than reading them as percentages."
    )
    st.caption(
        "The risk score ranks customers well but runs higher than real churn rates "
        "(the model is tuned to catch churners), so treat it as a relative score, not an exact probability."
    )
    st.caption("Total charges are estimated as monthly charges x tenure.")