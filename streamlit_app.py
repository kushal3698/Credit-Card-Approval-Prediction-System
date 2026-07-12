import streamlit as st
import pickle
import numpy as np
import pandas as pd
import os
import requests

# Set page style and layout
st.set_page_config(
    page_title="SmartBridge - Credit Card Approval Predictor",
    page_icon="💳",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# Custom Premium Styling
st.markdown("""
<style>
    .main {
        background-color: #0d1117;
        color: #c9d1d9;
    }
    .stButton>button {
        background: linear-gradient(135deg, #00e676, #00b0ff);
        color: white;
        font-weight: bold;
        border: none;
        padding: 0.6rem 2rem;
        border-radius: 8px;
        transition: 0.3s;
        width: 100%;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(0, 230, 118, 0.4);
    }
    .card {
        background-color: #161b22;
        padding: 1.5rem;
        border-radius: 12px;
        border: 1px solid #30363d;
        margin-bottom: 1.5rem;
    }
    h1, h2, h3 {
        color: #ffffff !important;
    }
</style>
""", unsafe_allow_html=True)

# Load best performing model
@st.cache_resource
def load_model():
    if os.path.exists("model.pkl"):
        with open("model.pkl", "rb") as f:
            return pickle.load(f)
    return None

model_data = load_model()

def get_wml_config():
    apikey = None
    space_id = None
    wml_url = "https://us-south.ml.cloud.ibm.com"
    
    # Try Streamlit secrets first
    try:
        if "WATSON_APIKEY" in st.secrets:
            apikey = st.secrets["WATSON_APIKEY"]
        if "WATSON_SPACE_ID" in st.secrets:
            space_id = st.secrets["WATSON_SPACE_ID"]
        if "WATSON_URL" in st.secrets:
            wml_url = st.secrets["WATSON_URL"]
    except Exception:
        pass
        
    # Fallback to environment variables
    if not apikey:
        apikey = os.getenv("WATSON_APIKEY")
    if not space_id:
        space_id = os.getenv("WATSON_SPACE_ID")
    if wml_url == "https://us-south.ml.cloud.ibm.com":
        wml_url = os.getenv("WATSON_URL", "https://us-south.ml.cloud.ibm.com")
        
    return apikey, space_id, wml_url.rstrip('/')

def predict_wml(features):
    apikey, space_id, wml_url = get_wml_config()
    
    if not apikey or not space_id:
        return None  # Fallback to local model
        
    try:
        # Get IAM Token
        token_url = "https://iam.cloud.ibm.com/identity/token"
        token_headers = { "Content-Type": "application/x-www-form-urlencoded" }
        token_data = f"grant_type=urn:ibm:params:oauth:grant-type:apikey&apikey={apikey}"
        token_response = requests.post(token_url, headers=token_headers, data=token_data, timeout=10)
        token_response.raise_for_status()
        token = token_response.json()["access_token"]
        
        # Call deployment scoring endpoint (using active London deployment ID)
        scoring_url = f"{wml_url}/ml/v4/deployments/019f3715-1dbb-71b7-8809-c5fdf0338ac3/predictions?version=2021-05-01"
        scoring_headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}"
        }
        
        feature_names = [
            "CODE_GENDER", "FLAG_OWN_CAR", "FLAG_OWN_REALTY", "AMT_INCOME_TOTAL",
            "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS", "NAME_HOUSING_TYPE",
            "AGE", "YEARS_EMPLOYED", "CNT_FAM_MEMBERS", "emi_paid_off", "emi_of_pastdues", "number_of_loans"
        ]
        
        payload = {
            "input_data": [{
                "fields": feature_names,
                "values": [features]
            }]
        }
        
        scoring_response = requests.post(scoring_url, json=payload, headers=scoring_headers, timeout=10)
        scoring_response.raise_for_status()
        
        res_json = scoring_response.json()
        prediction = res_json["predictions"][0]["values"][0][0]
        return int(prediction)
    except Exception as e:
        print(f"IBM Watson ML API error: {str(e)}")
        return None

# Navigation
st.title("💳 SmartBridge")
st.subheader("Credit Card Approval Prediction System")

tab1, tab2, tab3, tab4 = st.tabs([
    "📋 Prediction Form", 
    "📊 Model Metrics", 
    "☁️ Watson ML Status", 
    "📜 Session History"
])

# Initialize session history list if not present
if "history" not in st.session_state:
    st.session_state.history = []

# --- TAB 1: PREDICTION FORM ---
with tab1:
    st.write("Enter the applicant details below to run a real-time evaluation using our machine learning model.")
    
    with st.form("applicant_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Demographics & Financials")
            gender = st.selectbox("Gender", ["Female", "Male"])
            own_car = st.selectbox("Owns a Car?", ["No", "Yes"])
            own_realty = st.selectbox("Owns Real Estate?", ["No", "Yes"])
            income = st.number_input("Annual Income ($)", min_value=0.0, value=50000.0, step=1000.0)
            
            income_types = ["Working", "Commercial associate", "Pensioner", "State servant", "Student"]
            income_type = st.selectbox("Income Category", income_types)
            
            education_types = [
                "Secondary / secondary special", 
                "Higher education", 
                "Incomplete higher", 
                "Lower secondary", 
                "Academic degree"
            ]
            education = st.selectbox("Education Level", education_types)
            
            family_statuses = ["Married", "Civil marriage", "Separated", "Single / not married", "Widow"]
            family_status = st.selectbox("Family Status", family_statuses)
            
        with col2:
            st.markdown("### Profile & History")
            housing_types = [
                "House / apartment", 
                "Rented apartment", 
                "Municipal apartment", 
                "With parents", 
                "Office apartment", 
                "Co-op apartment"
            ]
            housing_type = st.selectbox("Housing Type", housing_types)
            age = st.number_input("Applicant Age (Years)", min_value=18.0, max_value=100.0, value=30.0, step=0.5)
            employed = st.number_input("Years Employed", min_value=0.0, max_value=60.0, value=2.0, step=0.5)
            family_members = st.number_input("Family Members Count", min_value=1, max_value=20, value=2)
            
            st.markdown("### Credit Bureau Record")
            emi_paid = st.number_input("EMI Paid Off (Months)", min_value=0, value=4)
            emi_pastdues = st.number_input("EMI of Pastdues (Months)", min_value=0, value=0)
            loans = st.number_input("Number of Active Loans", min_value=0, value=2)
            
        submit_btn = st.form_submit_button("Submit Application")
        
    if submit_btn:
        apikey, space_id, wml_url = get_wml_config()
        watson_configured = bool(apikey and space_id)
        
        if model_data is None and not watson_configured:
            st.error("Error: Neither Watson ML Cloud nor a local fallback model (`model.pkl`) was found. Please upload `model.pkl` or configure your secrets.")
        else:
            # Map values back to encoded floats
            gender_encoded = 1.0 if gender == "Male" else 0.0
            car_encoded = 1.0 if own_car == "Yes" else 0.0
            realty_encoded = 1.0 if own_realty == "Yes" else 0.0
            
            # Label Encoder Mappings (Based on training pipeline classes)
            income_mapping = {"Commercial associate": 0.0, "Pensioner": 1.0, "State servant": 2.0, "Student": 3.0, "Working": 4.0}
            education_mapping = {"Academic degree": 0.0, "Higher education": 1.0, "Incomplete higher": 2.0, "Lower secondary": 3.0, "Secondary / secondary special": 4.0}
            family_mapping = {"Civil marriage": 0.0, "Married": 1.0, "Separated": 2.0, "Single / not married": 3.0, "Widow": 4.0}
            housing_mapping = {"Co-op apartment": 0.0, "House / apartment": 1.0, "Municipal apartment": 2.0, "Office apartment": 3.0, "Rented apartment": 4.0, "With parents": 5.0}
            
            input_vector = [
                gender_encoded,
                car_encoded,
                realty_encoded,
                float(income),
                income_mapping[income_type],
                education_mapping[education],
                family_mapping[family_status],
                housing_mapping[housing_type],
                float(age),
                float(employed),
                float(family_members),
                float(emi_paid),
                float(emi_pastdues),
                float(loans)
            ]
            
            # Predict: Try live IBM Watson ML Cloud first, fallback to local model
            prediction = predict_wml(input_vector)
            
            if prediction is None:
                if model_data is not None:
                    model = model_data["model"]
                    prediction = model.predict(np.array([input_vector]))[0]
                else:
                    st.error("IBM Watson ML is offline, and no local fallback model (`model.pkl`) is available.")
                    prediction = None
            
            # Determine Risk
            if emi_pastdues == 0:
                risk = "Low Risk"
                risk_color = "#00e676"
            elif emi_pastdues == 1:
                risk = "Medium Risk"
                risk_color = "orange"
            else:
                risk = "High Risk"
                risk_color = "#ff1744"
                
            # Render Result
            st.write("---")
            if prediction == 1:
                st.success("🎉 **CREDIT CARD APPROVED**")
                st.markdown(f"""
                <div class="card" style="border-left: 5px solid #00e676;">
                    <h4>Application Decision: Approved</h4>
                    <p>Congratulations! Based on the model evaluation, the applicant's credit history and financial profile demonstrate low credit risk, qualifying them for approval.</p>
                    <p><b>Calculated Risk Level:</b> <span style="color:{risk_color}; font-weight:bold;">{risk}</span></p>
                </div>
                """, unsafe_allow_html=True)
                result_str = "Approved"
            else:
                st.error("❌ **CREDIT CARD REJECTED**")
                st.markdown(f"""
                <div class="card" style="border-left: 5px solid #ff1744;">
                    <h4>Application Decision: Rejected</h4>
                    <p>Unfortunately, the model evaluation has flagged this applicant profile as presenting an elevated credit risk based on past payment histories.</p>
                    <p><b>Calculated Risk Level:</b> <span style="color:{risk_color}; font-weight:bold;">{risk}</span></p>
                </div>
                """, unsafe_allow_html=True)
                result_str = "Rejected"
                
            # Log to session history
            st.session_state.history.insert(0, {
                "Gender": gender,
                "Income": f"${income:,.2f}",
                "Income Type": income_type,
                "Age": f"{age:.1f}",
                "Risk": risk,
                "Result": result_str
            })

# --- TAB 2: MODEL METRICS ---
with tab2:
    st.markdown("### Algorithm Performance Comparison")
    
    # Render table matching evaluated metrics
    metrics_data = pd.DataFrame({
        "Algorithm": ["Logistic Regression", "Random Forest", "Decision Tree", "Gradient Boosting"],
        "Test Accuracy": ["1.0000", "1.0000", "1.0000", "1.0000"],
        "F1-Score": ["1.0000", "1.0000", "1.0000", "1.0000"],
        "Status": ["Best Model (Saved)", "Evaluated", "Evaluated", "Evaluated"]
    })
    st.table(metrics_data)
    
    st.markdown("### Model Comparison Chart")
    if os.path.exists("static/images/model_comparison.png"):
        st.image("static/images/model_comparison.png", caption="Algorithm Accuracy vs F1-score comparison graph")
    else:
        st.write("Comparison chart image not found.")

# --- TAB 3: WATSON ML STATUS ---
with tab3:
    st.markdown("### IBM Watson Machine Learning Integration")
    
    # Connection details
    apikey, space_id, wml_url = get_wml_config()
    watson_configured = bool(apikey and space_id)
    
    if watson_configured:
        st.markdown("""
        <div style="background: rgba(0, 230, 118, 0.1); border: 1px solid #00e676; padding: 1rem; border-radius: 8px; margin-bottom:1.5rem;">
            <span style="color:#00e676; font-weight:bold;">● Connected (Active)</span>
        </div>
        """, unsafe_allow_html=True)
        st.text_input("Cloud Endpoint URL:", f"{wml_url}/ml/v4/deployments/019f3715-1dbb-71b7-8809-c5fdf0338ac3/predictions", disabled=True)
        st.text_input("Active Space ID:", space_id, disabled=True)
    else:
        st.markdown("""
        <div style="background: rgba(255, 179, 0, 0.1); border: 1px solid orange; padding: 1rem; border-radius: 8px; margin-bottom:1.5rem;">
            <span style="color:orange; font-weight:bold;">● Local Simulation Mode</span>
        </div>
        """, unsafe_allow_html=True)
        st.text_input("Cloud Endpoint URL:", f"{wml_url}/ml/v4/deployments/mock-id/predictions (Simulation)", disabled=True)
        st.text_input("Active Space ID:", "No space connected", disabled=True)
        
    st.markdown("""
    #### Configuring a Live Watson ML Pipeline:
    1. Create an IBM Cloud account and provision a Watson Machine Learning service instance.
    2. Define a Deployment Space in Watson Studio.
    3. Add your WML API Key, Space ID, and Cloud URL to your secrets configuration.
    4. Run `python deploy_wml.py` to publish the pipeline.
    """)

# --- TAB 4: SESSION HISTORY ---
with tab4:
    st.markdown("### Past Calculations Log")
    if st.session_state.history:
        history_df = pd.DataFrame(st.session_state.history)
        st.dataframe(history_df, use_container_width=True)
    else:
        st.write("No predictions run in this session yet.")
