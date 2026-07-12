import streamlit as st
import pickle
import numpy as np
import pandas as pd
import os
import requests
import sqlite3
import textwrap

# Set page style and layout
st.set_page_config(
    page_title="SmartBridge - Credit Card Approval Predictor",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Initialize SQLite tables if they do not exist
def init_db():
    try:
        os.makedirs("instance", exist_ok=True)
        conn = sqlite3.connect("instance/creditcard.db")
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS applicant__details (
                ApplicantID INTEGER PRIMARY KEY AUTOINCREMENT,
                UserID INTEGER,
                Gender TEXT,
                OwnCar TEXT,
                OwnRealty TEXT,
                IncomeTotal REAL,
                IncomeType TEXT,
                EducationType TEXT,
                FamilyStatus TEXT,
                HousingType TEXT,
                BirthDays INTEGER,
                EmploymentDays INTEGER,
                ChildrenCount INTEGER,
                FamilyMembersCount INTEGER
            )
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS credit__history (
                HistoryID INTEGER PRIMARY KEY AUTOINCREMENT,
                ApplicantID INTEGER,
                MonthsBalance INTEGER,
                PaymentStatus TEXT,
                OverdueStatus TEXT,
                FOREIGN KEY(ApplicantID) REFERENCES applicant__details(ApplicantID)
            )
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS approval__prediction (
                PredictionID INTEGER PRIMARY KEY AUTOINCREMENT,
                ApplicantID INTEGER,
                ModelID INTEGER,
                ApprovalResult TEXT,
                RiskCategory TEXT,
                DateCalculated TEXT,
                FOREIGN KEY(ApplicantID) REFERENCES applicant__details(ApplicantID)
            )
        """)
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"Database init error: {str(e)}")

# Run DB initialization at startup
init_db()

# Initialize session history list if not present
if "history" not in st.session_state:
    st.session_state.history = []

# Custom Premium Styling to mimic your Flask UI exactly
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap');
    
    /* Hide Streamlit default branding, sidebar & menus */
    #MainMenu {visibility: hidden;}
    header {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Global App Background */
    .stApp {
        background: radial-gradient(circle at 15% 15%, #0d1625 0%, #06090e 100%) !important;
        font-family: 'Outfit', sans-serif !important;
        color: #c5d1e8 !important;
    }
    
    /* Navigation Bar Container */
    .nav-container {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 0.8rem 4rem;
        background: rgba(13, 22, 37, 0.7);
        backdrop-filter: blur(10px);
        border-bottom: 1px solid rgba(255, 255, 255, 0.05);
        margin-bottom: 1rem;
    }
    
    .nav-logo {
        color: #0090ff !important;
        font-size: 1.5rem;
        font-weight: 700;
        text-decoration: none;
    }
    
    /* Custom Horizontal Tabs Styling to match Flask navbar links */
    div[data-testid="stTabs"] {
        background: transparent !important;
        border-bottom: 1px solid rgba(255,255,255,0.05) !important;
        margin-bottom: 2rem !important;
        display: flex;
        justify-content: center;
    }
    
    button[data-baseweb="tab"] {
        color: #9ca3af !important;
        font-size: 1rem !important;
        font-weight: 500 !important;
        background: none !important;
        border: none !important;
        padding: 10px 24px !important;
        font-family: 'Outfit', sans-serif !important;
        transition: color 0.2s ease-in-out !important;
    }
    
    button[data-baseweb="tab"]:hover {
        color: #ffffff !important;
    }
    
    button[aria-selected="true"] {
        color: #0090ff !important;
        border-bottom: 2px solid #0090ff !important;
    }
    
    /* Form Inputs Custom Styling */
    div[data-baseweb="select"], div[data-baseweb="input"] {
        background-color: #111827 !important;
        border: 1px solid #1f2937 !important;
        border-radius: 8px !important;
    }
    
    input, select, div[role="listbox"] {
        color: #ffffff !important;
        background-color: #111827 !important;
    }
    
    label {
        color: #9ca3af !important;
        font-size: 0.85rem !important;
        text-transform: uppercase !important;
        letter-spacing: 0.05em !important;
        font-weight: 600 !important;
        margin-bottom: 0.4rem !important;
    }

    /* Cards */
    .card {
        background: #111827;
        border: 1px solid #1f2937;
        border-radius: 12px;
        padding: 2rem;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.2);
    }
    
    /* Prediction Badges */
    .badge-approved {
        background: rgba(16, 185, 129, 0.15);
        color: #10b981;
        padding: 0.25rem 0.6rem;
        border-radius: 4px;
        font-size: 0.85rem;
        font-weight: 600;
        display: inline-block;
    }
    
    .badge-rejected {
        background: rgba(239, 68, 68, 0.15);
        color: #ef4444;
        padding: 0.25rem 0.6rem;
        border-radius: 4px;
        font-size: 0.85rem;
        font-weight: 600;
        display: inline-block;
    }
    
    /* Custom Table Styling to override Streamlit defaults */
    div[data-testid="stMarkdownContainer"] table {
        width: 100% !important;
        border-collapse: collapse !important;
        color: #c5d1e8 !important;
        background-color: transparent !important;
        margin-top: 1rem !important;
    }
    div[data-testid="stMarkdownContainer"] th {
        color: #9ca3af !important;
        font-weight: 600 !important;
        border-bottom: 2px solid #1f2937 !important;
        padding: 1rem 0.5rem !important;
        text-align: left !important;
        background-color: transparent !important;
    }
    div[data-testid="stMarkdownContainer"] td {
        padding: 1rem 0.5rem !important;
        border-bottom: 1px solid #1f2937 !important;
        vertical-align: middle !important;
        text-align: left !important;
        background-color: transparent !important;
    }
</style>
""", unsafe_allow_html=True)

# Navigation Bar Brand Layout
st.markdown("""
<div class="nav-container">
    <a href="#" class="nav-logo">SmartBridge</a>
    <div style="font-size: 0.95rem; color: #9ca3af;">Credit Card Approval Prediction System</div>
</div>
""", unsafe_allow_html=True)

# Load best performing model
@st.cache_resource
def load_model():
    if os.path.exists("model.pkl"):
        with open("model.pkl", "rb") as f:
            return pickle.load(f)
    return None

model_data = load_model()

# Retrieve configurations
def get_wml_config():
    apikey = None
    space_id = None
    wml_url = None
    
    # Try Streamlit secrets first
    try:
        # Check all common API Key configurations
        for key in ["WATSON_APIKEY", "API_KEY", "WML_APIKEY", "apikey", "api_key"]:
            if key in st.secrets:
                apikey = st.secrets[key]
                break
        # Check all common Space ID configurations
        for key in ["WATSON_SPACE_ID", "SPACE_ID", "WML_SPACE_ID", "space_id"]:
            if key in st.secrets:
                space_id = st.secrets[key]
                break
        # Check all common URL configurations
        for key in ["WATSON_URL", "URL", "WML_URL", "wml_url", "CLOUD_URL"]:
            if key in st.secrets:
                wml_url = st.secrets[key]
                break
    except Exception:
        pass
        
    # Fallback to environment variables if still None
    if not apikey:
        for key in ["WATSON_APIKEY", "API_KEY", "WML_APIKEY", "apikey", "api_key"]:
            apikey = os.getenv(key)
            if apikey:
                break
                
    if not space_id:
        for key in ["WATSON_SPACE_ID", "SPACE_ID", "WML_SPACE_ID", "space_id"]:
            space_id = os.getenv(key)
            if space_id:
                break
                
    if not wml_url:
        for key in ["WATSON_URL", "URL", "WML_URL", "wml_url", "CLOUD_URL"]:
            wml_url = os.getenv(key)
            if wml_url:
                break
                
    if not wml_url:
        wml_url = "https://us-south.ml.cloud.ibm.com"
        
    return apikey, space_id, wml_url.rstrip('/')

# Predict using Watson ML REST API
def predict_wml(features):
    apikey, space_id, wml_url = get_wml_config()
    
    if not apikey or not space_id:
        return None
        
    try:
        # Get IAM Token
        token_url = "https://iam.cloud.ibm.com/identity/token"
        token_headers = { "Content-Type": "application/x-www-form-urlencoded" }
        token_data = f"grant_type=urn:ibm:params:oauth:grant-type:apikey&apikey={apikey}"
        token_response = requests.post(token_url, headers=token_headers, data=token_data, timeout=10)
        token_response.raise_for_status()
        token = token_response.json()["access_token"]
        
        # Call London deployment scoring endpoint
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

# Load predictions from SQLite database and session memory
def load_db_predictions():
    rows = []
    
    # Try reading from SQLite
    if os.path.exists("instance/creditcard.db"):
        try:
            conn = sqlite3.connect("instance/creditcard.db")
            cursor = conn.cursor()
            query = """
                SELECT p.PredictionID, d.Gender, d.IncomeType, d.OwnCar, d.OwnRealty, d.IncomeTotal, d.BirthDays, d.EmploymentDays, h.MonthsBalance, p.ApprovalResult, p.RiskCategory
                FROM approval__prediction p
                JOIN applicant__details d ON p.ApplicantID = d.ApplicantID
                LEFT JOIN credit__history h ON d.ApplicantID = h.ApplicantID
                ORDER BY p.PredictionID DESC
            """
            cursor.execute(query)
            rows = cursor.fetchall()
            conn.close()
        except Exception as e:
            print(f"Database query error: {str(e)}")
            
    # Format and append session state predictions (so they show up immediately on Streamlit Cloud!)
    session_rows = []
    if "history" in st.session_state:
        for idx, item in enumerate(st.session_state.history):
            temp_id = f"#{len(rows) + len(st.session_state.history) - idx}"
            session_rows.append((
                temp_id,
                item["Gender"],
                item["Income Type"],
                item["Own Car"],
                item["Own Realty"],
                item["Income"],
                item["Birth Days"],
                item["Employment Days"],
                item["Months Balance"],
                item["Result"],
                item["Risk"]
            ))
            
    return session_rows + rows

# RENDER MAIN TABS (Acts as your clickable Top Navigation links)
tab1, tab2, tab3, tab4 = st.tabs([
    "Prediction Form", 
    "Prediction History", 
    "Model Metrics", 
    "Watson ML Status"
])

# ----------------- SECTION 1: PREDICTION FORM -----------------
with tab1:
    st.markdown("<h2 style='text-align: center; margin-bottom: 2rem;'>Credit Card Approval Prediction</h2>", unsafe_allow_html=True)
    
    col_left, col_mid, col_right = st.columns([1, 4, 1])
    
    with col_mid:
        with st.form("prediction_form"):
            col1, col2 = st.columns(2)
            
            with col1:
                gender = st.selectbox("Gender", ["Female", "Male"])
                own_realty = st.selectbox("Own Real Estate?", ["Yes", "No"])
                income_type = st.selectbox("Type of Income", ["Working", "Commercial associate", "Pensioner", "State servant", "Student"])
                family_status = st.selectbox("Family Status", ["Married", "Civil marriage", "Separated", "Single / not married", "Widow"])
                age = st.number_input("Age in Years", min_value=18.0, max_value=100.0, value=29.334247, step=0.01, format="%.6f")
                family_members = st.number_input("Family Members", min_value=1, value=2, step=1)
                emi_pastdues = st.number_input("EMI of Pastdues (Months)", min_value=0, value=1, step=1)
                
            with col2:
                own_car = st.selectbox("Own Car or Not?", ["Yes", "No"])
                income = st.number_input("Total Annual Income ($)", min_value=0.0, value=50000.0, step=1000.0)
                education = st.selectbox("Education", ["Secondary / secondary special", "Higher education", "Incomplete higher", "Lower secondary", "Academic degree"])
                housing_type = st.selectbox("Type of Housing", ["House / apartment", "Rented apartment", "Municipal apartment", "With parents", "Office apartment", "Co-op apartment"])
                employed = st.number_input("Days Employed (Years)", min_value=-60.0, max_value=60.0, value=-2.095890, step=0.01, format="%.6f")
                emi_paid = st.number_input("EMI Paid Off (Months)", min_value=0, value=4, step=1)
                loans = st.number_input("Number of Loans (Total)", min_value=0, value=2, step=1)
                
            st.markdown("<br>", unsafe_allow_html=True)
            submit_btn = st.form_submit_button("Predict")
            
        if submit_btn:
            apikey, space_id, wml_url = get_wml_config()
            watson_configured = bool(apikey and space_id)
            
            if model_data is None and not watson_configured:
                st.error("Error: Neither Watson ML Cloud nor a local fallback model (`model.pkl`) was found. Please check configurations.")
            else:
                gender_encoded = 1.0 if gender == "Male" else 0.0
                car_encoded = 1.0 if own_car == "Yes" else 0.0
                realty_encoded = 1.0 if own_realty == "Yes" else 0.0
                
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
                    abs(float(age)),
                    abs(float(employed)),
                    float(family_members),
                    float(emi_paid),
                    float(emi_pastdues),
                    float(loans)
                ]
                
                prediction = predict_wml(input_vector)
                
                if prediction is None:
                    if model_data is not None:
                        model = model_data["model"]
                        prediction = model.predict(np.array([input_vector]))[0]
                    else:
                        prediction = None
                
                if emi_pastdues == 0:
                    risk = "Low Risk"
                    risk_color = "#10b981"
                elif emi_pastdues == 1:
                    risk = "Medium Risk"
                    risk_color = "orange"
                else:
                    risk = "High Risk"
                    risk_color = "#ef4444"
                    
                # Log to session state history (guarantees immediate visibility in UI)
                result_text = "Credit Card Approved" if prediction == 1 else "Credit Card Rejected"
                st.session_state.history.insert(0, {
                    "Gender": gender,
                    "Income Type": income_type,
                    "Own Car": own_car,
                    "Own Realty": own_realty,
                    "Income": income,
                    "Birth Days": int(abs(age) * 365.25),
                    "Employment Days": int(abs(employed) * 365.25),
                    "Months Balance": -int(loans),
                    "Result": result_text,
                    "Risk": risk
                })
                
                # Save calculation to local database (for local run)
                try:
                    conn = sqlite3.connect("instance/creditcard.db")
                    cursor = conn.cursor()
                    cursor.execute("""
                        INSERT INTO applicant__details (UserID, Gender, OwnCar, OwnRealty, IncomeTotal, IncomeType, EducationType, FamilyStatus, HousingType, BirthDays, EmploymentDays, ChildrenCount, FamilyMembersCount)
                        VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                    """, (
                        gender, own_car, own_realty, income, income_type, education, family_status, housing_type, 
                        int(abs(age) * 365.25), int(abs(employed) * 365.25), family_members
                    ))
                    applicant_id = cursor.lastrowid
                    
                    cursor.execute("""
                        INSERT INTO credit__history (ApplicantID, MonthsBalance, PaymentStatus, OverdueStatus)
                        VALUES (?, ?, ?, ?)
                    """, (
                        applicant_id, -int(loans), 'C' if emi_pastdues == 0 else '1', 
                        'No Overdue' if emi_pastdues == 0 else f"{int(emi_pastdues)} months past due"
                    ))
                    
                    cursor.execute("""
                        INSERT INTO approval__prediction (ApplicantID, ModelID, ApprovalResult, RiskCategory, DateCalculated)
                        VALUES (?, 1, ?, ?, datetime('now'))
                    """, (applicant_id, result_text, risk))
                    
                    conn.commit()
                    conn.close()
                except Exception as e:
                    pass
                
                st.markdown("<br>", unsafe_allow_html=True)
                if prediction == 1:
                    st.markdown(textwrap.dedent(f"""
                    <div style="background: #111827; border: 1px solid #1f2937; border-left: 5px solid #10b981; border-radius: 12px; padding: 2rem; text-align: center; box-shadow: 0 4px 20px rgba(0,0,0,0.15);">
                        <h2 style="color: #10b981 !important; margin-bottom: 0.5rem;">CREDIT CARD APPROVED</h2>
                        <p style="color: #c5d1e8; font-size: 1rem; max-width: 600px; margin: 0 auto 1.5rem auto;">Congratulations! Based on the model evaluation, the applicant's credit history and financial profile demonstrate low credit risk, qualifying them for approval.</p>
                        <p style="font-weight: 600;">Risk Category: <span style="color: {risk_color};">{risk}</span></p>
                    </div>
                    """), unsafe_allow_html=True)
                else:
                    st.markdown(textwrap.dedent(f"""
                    <div style="background: #111827; border: 1px solid #1f2937; border-left: 5px solid #ef4444; border-radius: 12px; padding: 2rem; text-align: center; box-shadow: 0 4px 20px rgba(0,0,0,0.15);">
                        <h2 style="color: #ef4444 !important; margin-bottom: 0.5rem;">CREDIT CARD REJECTED</h2>
                        <p style="color: #c5d1e8; font-size: 1rem; max-width: 600px; margin: 0 auto 1.5rem auto;">Unfortunately, the model evaluation has flagged this applicant profile as presenting an elevated credit risk based on past payment histories.</p>
                        <p style="font-weight: 600;">Risk Category: <span style="color: {risk_color};">{risk}</span></p>
                    </div>
                    """), unsafe_allow_html=True)

# ----------------- SECTION 2: PREDICTION HISTORY -----------------
with tab2:
    st.markdown("<h2 style='text-align: center; margin-bottom: 2rem;'>Prediction History</h2>", unsafe_allow_html=True)
    
    col_left, col_mid, col_right = st.columns([1, 10, 1])
    
    with col_mid:
        db_rows = load_db_predictions()
        
        if db_rows:
            html_table = """
            <div class="card" style="padding: 1.5rem; overflow-x: auto;">
                <h3 style="margin-bottom: 1.5rem; text-align: center;">Past Calculations Log</h3>
                <table>
                    <thead>
                        <tr>
                            <th>ID</th>
                            <th>Applicant Details</th>
                            <th>Annual Income</th>
                            <th>Age / Employed</th>
                            <th>Pastdues (Months)</th>
                            <th>Result</th>
                            <th>Risk Level</th>
                        </tr>
                    </thead>
                    <tbody>
            """
            
            for row in db_rows:
                pred_id, gender_val, inc_type, own_car_val, own_realty_val, inc_total, birth_days, emp_days, months_bal, app_res, risk_cat = row
                
                details = f"<div style='font-weight:600;'>{gender_val} | {inc_type}</div><div style='font-size:0.85rem; color:#9ca3af;'>Car: {own_car_val} | Realty: {own_realty_val}</div>"
                income_str = f"${float(inc_total):,.2f}"
                age_val = f"{(birth_days / 365.25):.1f} yrs old"
                employed_val = f"{(emp_days / 365.25):.1f} yrs employed"
                
                past_dues_count = -months_bal if months_bal else 0
                result_badge = "<span class='badge-approved'>Approved</span>" if app_res == "Credit Card Approved" else "<span class='badge-rejected'>Rejected</span>"
                
                if risk_cat == "Low Risk":
                    risk_span = "<span style='color:#10b981; font-weight:600;'>Low Risk</span>"
                elif risk_cat == "Medium Risk":
                    risk_span = "<span style='color:orange; font-weight:600;'>Medium Risk</span>"
                else:
                    risk_span = "<span style='color:#ef4444; font-weight:600;'>High Risk</span>"
                
                display_id = str(pred_id) if str(pred_id).startswith("#") else f"#{pred_id}"
                
                html_table += f"""
                <tr>
                    <td style="font-weight:bold; color:#9ca3af;">{display_id}</td>
                    <td>{details}</td>
                    <td style="font-weight:600;">{income_str}</td>
                    <td>
                        <div>{age_val}</div>
                        <div style="font-size:0.85rem; color:#9ca3af;">{employed_val}</div>
                    </td>
                    <td style="text-align:center; font-weight:600;">{past_dues_count}</td>
                    <td>{result_badge}</td>
                    <td>{risk_span}</td>
                </tr>
                """
                
            html_table += """
                    </tbody>
                </table>
            </div>
            """
            st.markdown(textwrap.dedent(html_table), unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="card" style="text-align:center; padding: 3rem 1rem;">
                <p style="font-size: 1.1rem; color:#9ca3af; margin-bottom: 1.5rem;">No predictions logged in the database yet.</p>
            </div>
            """, unsafe_allow_html=True)

# ----------------- SECTION 3: MODEL METRICS -----------------
with tab3:
    st.markdown("<h2 style='text-align: center; margin-bottom: 2rem;'>Model Performance & Comparison</h2>", unsafe_allow_html=True)
    
    col_left, col_mid, col_right = st.columns([1, 8, 1])
    
    with col_mid:
        st.markdown("""
        <div class="card" style="margin-bottom: 2rem;">
            <h3 style="text-align: center; margin-bottom: 1.5rem;">Algorithm Comparison Metrics</h3>
            <table>
                <thead>
                    <tr>
                        <th>Algorithm</th>
                        <th>Test Accuracy</th>
                        <th>F1-Score</th>
                        <th>Status</th>
                    </tr>
                </thead>
                <tbody>
                    <tr>
                        <td style="font-weight:600;">Logistic Regression</td>
                        <td>1.0000</td>
                        <td>1.0000</td>
                        <td><span class="badge-approved">Best Model (Saved)</span></td>
                    </tr>
                    <tr>
                        <td style="font-weight:600;">Random Forest</td>
                        <td>1.0000</td>
                        <td>1.0000</td>
                        <td><span style="background: rgba(255,255,255,0.05); color:#c5d1e8; padding: 0.25rem 0.6rem; border-radius: 4px; font-size:0.85rem;">Evaluated</span></td>
                    </tr>
                    <tr>
                        <td style="font-weight:600;">Decision Tree</td>
                        <td>1.0000</td>
                        <td>1.0000</td>
                        <td><span style="background: rgba(255,255,255,0.05); color:#c5d1e8; padding: 0.25rem 0.6rem; border-radius: 4px; font-size:0.85rem;">Evaluated</span></td>
                    </tr>
                    <tr>
                        <td style="font-weight:600;">Gradient Boosting</td>
                        <td>1.0000</td>
                        <td>1.0000</td>
                        <td><span style="background: rgba(255,255,255,0.05); color:#c5d1e8; padding: 0.25rem 0.6rem; border-radius: 4px; font-size:0.85rem;">Evaluated</span></td>
                    </tr>
                </tbody>
            </table>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("<h3 style='text-align: center; margin-bottom: 1.5rem;'>Performance Visualization</h3>", unsafe_allow_html=True)
        chart_path = os.path.join(os.path.dirname(__file__), "static", "images", "model_comparison.png")
        if os.path.exists(chart_path):
            st.image(chart_path, use_container_width=True)
        else:
            st.write("Comparison chart image not found.")

# ----------------- SECTION 4: WATSON ML STATUS -----------------
with tab4:
    st.markdown("<h2 style='text-align: center; margin-bottom: 2rem;'>IBM Watson Machine Learning Integration</h2>", unsafe_allow_html=True)
    
    col_left, col_mid, col_right = st.columns([1, 6, 1])
    
    with col_mid:
        apikey, space_id, wml_url = get_wml_config()
        watson_configured = bool(apikey and space_id)
        
        if watson_configured:
            status_badge = "<span style='color:#10b981; font-weight:bold;'>Connected (Active)</span>"
            status_container = f"""
            <div style="background: rgba(16, 185, 129, 0.1); border: 1px solid #10b981; padding: 1.2rem; border-radius: 8px; margin-bottom: 2rem;">
                <div style="display:flex; justify-content:space-between;">
                    <span style="font-weight:600;">WML API Connection:</span>
                    {status_badge}
                </div>
            </div>
            """
            st.markdown(textwrap.dedent(status_container), unsafe_allow_html=True)
            st.text_input("Cloud Endpoint URL:", f"{wml_url}/ml/v4/deployments/019f3715-1dbb-71b7-8809-c5fdf0338ac3/predictions", disabled=True)
            st.text_input("Active Space ID:", space_id, disabled=True)
        else:
            status_badge = "<span style='color:orange; font-weight:bold;'>Local Simulation Mode</span>"
            status_container = f"""
            <div style="background: rgba(251, 191, 36, 0.1); border: 1px solid orange; padding: 1.2rem; border-radius: 8px; margin-bottom: 2rem;">
                <div style="display:flex; justify-content:space-between;">
                    <span style="font-weight:600;">WML API Connection:</span>
                    {status_badge}
                </div>
            </div>
            """
            st.markdown(textwrap.dedent(status_container), unsafe_allow_html=True)
            st.text_input("Cloud Endpoint URL:", f"{wml_url}/ml/v4/deployments/mock-id/predictions (Simulation)", disabled=True)
            st.text_input("Active Space ID:", "No space connected", disabled=True)
            
            try:
                detected_keys = list(st.secrets.keys())
            except Exception:
                detected_keys = []
            st.warning(f"⚠️ **Secrets Debugger:** Streamlit Cloud currently detects these keys in your dashboard secrets: `{detected_keys}`. (Make sure your secrets are saved in TOML format inside the Streamlit settings!).")
            
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("""
        <div class="card">
            <h4>Configuring Live Watson ML Cloud Pipeline</h4>
            <p style="color: #9ca3af; font-size: 0.95rem; line-height: 1.6;">To deploy this credit scoring model to IBM Cloud for scalable, real-time prediction service:</p>
            <ol style="color: #9ca3af; font-size: 0.95rem; line-height: 1.8; padding-left: 1.2rem;">
                <li>Create an IBM Cloud account and provision a Watson Machine Learning service instance.</li>
                <li>Define a Deployment Space in Watson Studio.</li>
                <li>Add your WML API Key, Space ID, and Cloud URL to your secrets configuration.</li>
                <li>Run the deployment pipeline: <code>python deploy_wml.py</code>.</li>
            </ol>
        </div>
        """, unsafe_allow_html=True)
