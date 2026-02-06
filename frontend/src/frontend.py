import streamlit as st
import requests
import pandas as pd
import json
import os 

# API URL'ini ortam değişkeninden al, yoksa varsayılanı kullan
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

# API Address
# API_URL = "http://127.0.0.1:8000"

# Page Configuration
st.set_page_config(page_title="Smart Retention System", page_icon="🚀", layout="wide")

def login():
    st.sidebar.title("🔐 Login")
    username = st.sidebar.text_input("Username")
    password = st.sidebar.text_input("Password", type="password")
    
    if st.sidebar.button("Login"):
        try:
            response = requests.post(
                f"{API_URL}/token",
                data={"username": username, "password": password}
            )
            if response.status_code == 200:
                token = response.json().get("access_token")
                st.session_state["jwt_token"] = token
                st.sidebar.success("Login Successful!")
                st.rerun()
            else:
                st.sidebar.error("Invalid username or password")
        except Exception as e:
            st.sidebar.error(f"API Error: {e}")

def main_app():
    st.title("🚀 Smart Retention System")
    st.markdown("---")
    
    # Token Check
    if "jwt_token" not in st.session_state:
        st.warning("Please login from the sidebar to access the system.")
        login()
        return

    headers = {"Authorization": f"Bearer {st.session_state['jwt_token']}"}
    
    # Logout Button
    if st.sidebar.button("Logout"):
        del st.session_state["jwt_token"]
        st.rerun()

    # Tabs
    tab1, tab2 = st.tabs(["📊 Churn Analysis", "🤖 Campaign Generator"])

    # --- TAB 1: ML PREDICTION ---
    with tab1:
        st.header("Customer Risk Analysis")
        st.markdown("Enter customer details below to predict churn probability.")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            tenure = st.number_input("Tenure (Months)", min_value=0, value=12)
            contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
            monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, value=70.0)
        
        with col2:
            internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
            tech_support = st.selectbox("Tech Support?", ["Yes", "No", "No internet service"])
            payment_method = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])

        with col3:
             senior_citizen = st.selectbox("Senior Citizen?", [0, 1], help="0: No, 1: Yes")
             total_charges = st.number_input("Total Charges ($)", min_value=0.0, value=monthly_charges * tenure)
        
        if st.button("Analyze Customer", type="primary"):
            # Payload matching the Pydantic schema
            payload = {
                "gender": "Male", "SeniorCitizen": senior_citizen, "Partner": "No", "Dependents": "No",
                "tenure": tenure, "PhoneService": "Yes", "MultipleLines": "No",
                "InternetService": internet_service, "OnlineSecurity": "No", "OnlineBackup": "No",
                "DeviceProtection": "No", "TechSupport": tech_support, "StreamingTV": "No",
                "StreamingMovies": "No", "Contract": contract, "PaperlessBilling": "Yes",
                "PaymentMethod": payment_method, "MonthlyCharges": monthly_charges, "TotalCharges": total_charges
            }
            
            with st.spinner("Model is running..."):
                try:
                    resp = requests.post(f"{API_URL}/predict_churn", json=payload, headers=headers)
                    if resp.status_code == 200:
                        result = resp.json()
                        
                        # Save results to session state for Tab 2
                        st.session_state["last_result"] = result
                        st.session_state["last_customer"] = payload
                        
                        col_res1, col_res2 = st.columns(2)
                        col_res1.metric("Churn Prediction", result['churn_prediction'], delta_color="inverse")
                        col_res1.metric("Churn Probability", f"%{result['churn_probability']*100:.2f}")
                        col_res2.info(f"🚨 Identified Risk Factor: **{result['risk_factor']}**")
                        
                        if result['churn_prediction'] == "Yes":
                            st.error("⚠️ High Risk Customer! Please proceed to the Campaign Generator tab.")
                        else:
                            st.success("✅ Customer appears safe.")
                            
                    else:
                        st.error(f"Server Error: {resp.text}")
                except Exception as e:
                    st.error(f"Connection Error: {e}")

    # --- TAB 2: LLM CAMPAIGN ---
    with tab2:
        st.header("🤖 AI-Powered Retention Email")
        st.markdown("Generate a personalized email using Llama 3 based on the risk analysis.")
        
        if "last_result" not in st.session_state:
            st.warning("Please perform a 'Churn Analysis' in the previous tab first.")
        else:
            result = st.session_state["last_result"]
            customer = st.session_state["last_customer"]
            
            st.write("Current Analysis Context:")
            st.json(result)
            
            if st.button("Generate Email Draft ✨"):
                with st.spinner("Llama 3 is thinking and writing..."):
                    llm_payload = {
                        "customer_info": customer,
                        "churn_reason": result["risk_factor"]
                    }
                    
                    try:
                        resp = requests.post(f"{API_URL}/generate_campaign", json=llm_payload, headers=headers)
                        if resp.status_code == 200:
                            email_content = resp.json()["email_content"]
                            st.subheader("Generated Email Draft:")
                            st.text_area("Copyable Text", email_content, height=350)
                        else:
                            st.error("LLM Service did not respond.")
                    except Exception as e:
                        st.error(f"Error: {e}")

if __name__ == "__main__":
    main_app()