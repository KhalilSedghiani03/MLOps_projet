import streamlit as st
import requests

# Configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide",
)

API_URL = "http://127.0.0.1:8000"

# Header
st.title("📊 Customer Churn Prediction")
st.write(
    "Predict whether a bank customer is likely to leave " "using Machine Learning."
)

st.divider()

# API connection
st.sidebar.subheader("🔌 API Connection")

try:
    response = requests.get(
        f"{API_URL}/health",
        timeout=3,
    )

    if response.status_code == 200:
        st.sidebar.success("FastAPI is connected and operational.")
    else:
        st.sidebar.error("API connection error.")

except requests.exceptions.RequestException:
    st.sidebar.error("Unable to connect to FastAPI.")

st.divider()

# Prediction form
st.subheader("🔮 Customer Information")

with st.form("customer_form"):

    # Personal Information
    st.markdown("### 👤 Personal Information")

    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox(
            "Gender",
            ["Male", "Female"],
        )

    with col2:
        age = st.number_input(
            "Age",
            min_value=18,
            max_value=100,
            value=35,
        )

    st.divider()

    # Banking Information
    st.markdown("### 🏦 Banking Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        credit_score = st.number_input(
            "Credit Score",
            min_value=0,
            max_value=1000,
            value=650,
        )

    with col2:
        tenure = st.number_input(
            "Tenure (Years)",
            min_value=0,
            max_value=10,
            value=5,
        )

    with col3:
        balance = st.number_input(
            "Account Balance",
            min_value=0.0,
            value=50000.0,
            step=1000.0,
        )

    col1, col2 = st.columns(2)

    with col1:
        num_products = st.number_input(
            "Number of Products",
            min_value=1,
            max_value=10,
            value=2,
        )

    with col2:
        estimated_salary = st.number_input(
            "Estimated Salary",
            min_value=0.0,
            value=50000.0,
            step=1000.0,
        )

    st.divider()

    # Account Information
    st.markdown("### 💳 Account Information")

    col1, col2 = st.columns(2)

    with col1:
        has_card = st.selectbox(
            "Has Credit Card?",
            ["Yes", "No"],
        )

    with col2:
        is_active = st.selectbox(
            "Is Active Member?",
            ["Yes", "No"],
        )

    submitted = st.form_submit_button(
        "🔮 Predict Churn",
        use_container_width=True,
    )

if submitted:

    # Convert readable values into numerical values
    customer_data = {
        "CreditScore": int(credit_score),
        "Gender": 1 if gender == "Male" else 0,
        "Age": int(age),
        "Tenure": int(tenure),
        "Balance": float(balance),
        "NumOfProducts": int(num_products),
        "HasCrCard": 1 if has_card == "Yes" else 0,
        "IsActiveMember": 1 if is_active == "Yes" else 0,
        "EstimatedSalary": float(estimated_salary),
    }

    try:
        with st.spinner("Generating prediction..."):
            response = requests.post(
                f"{API_URL}/predict",
                json=customer_data,
                timeout=15,
            )

        if response.status_code == 200:

            result = response.json()

            st.divider()
            st.subheader("📊 Prediction Result")

            if result["churn"]:
                st.error("⚠️ Customer is likely to leave the bank.")
            else:
                st.success("✅ Customer is unlikely to leave the bank.")

            st.metric(
                "Churn Prediction",
                "Yes" if result["churn"] else "No",
            )

            st.write(result["message"])

        elif response.status_code == 422:
            st.error("Invalid customer data. Please check your inputs.")

        elif response.status_code >= 500:
            st.error("Internal server error. Please try again later.")

        else:
            st.error(f"Prediction failed: {response.status_code}")

    except requests.exceptions.RequestException:
        st.error("API communication error. Please check if FastAPI is running.")
