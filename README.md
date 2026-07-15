# Credit Card Approval Prediction System

This project implements an end-to-end automated machine learning pipeline and a interactive web application to predict whether a credit card application should be approved or rejected.

The system connects a Flask/Streamlit-based frontend dashboard with a scikit-learn classification model and logs all prediction histories into a local SQLite database, as well as providing integration to deploy the model live on **IBM Watson Machine Learning**.

---

## 🚀 Live Demo on Streamlit Cloud

The application is deployed and accessible live:
* **[Live Streamlit Dashboard](https://kushal3698-credit-card-approval-prediction-system.streamlit.app/)**
* *(Alternative Link: [Streamlit Share](https://share.streamlit.io/kushal3698/Credit-Card-Approval-Prediction-System/main/streamlit_app.py))*

---

## 📁 Project Directory Structure

```
creditcard/
│
├── static/
│   ├── css/
│   │   └── style.css            # Dark-theme glassmorphism styling
│   └── images/
│       ├── correlation_heatmap.png
│       ├── model_comparison.png
│       └── occupation_countplot.png
│
├── templates/
│   ├── base.html                # Shared navbar and layout
│   ├── index.html               # 14-field prediction form
│   ├── result.html              # Approved/Rejected prediction badge
│   ├── model_metrics.html       # Chart and metrics table dashboard
│   └── watson.html              # IBM Cloud pipeline status page
│
├── instance/
│   └── creditcard.db            # SQLite prediction records database
│
├── data/                        # Downloaded raw CSV records
├── app.py                       # Main Flask server side script
├── train.py                     # ML training pipeline script
├── models.py                    # SQLAlchemy ERD database models
├── deploy_wml.py                # IBM Watson ML cloud deployment pipeline
├── requirements.txt             # Python packages manifest
├── .env                         # Environment keys and credentials
└── README.md                    # Setup and guide documentation
```

---

## 🛠️ Step-by-Step Setup Guide

### 1. Installation & Environment Setup
Ensure you have Python 3.10+ installed. Open your command terminal (or Anaconda Prompt), navigate to this project folder, and run:
```bash
pip install -r requirements.txt
```

### 2. Configure Credentials (`.env`)
Create/open your `.env` file and set your keys to enable live Watson ML deployments:
```env
SECRET_KEY=your_flask_secret_key
DATABASE_URL=sqlite:///creditcard.db

WATSON_APIKEY=your_ibm_cloud_iam_apikey
WATSON_SPACE_ID=your_deployment_space_guid
WATSON_URL=https://eu-gb.ml.cloud.ibm.com
```

### 3. Run Machine Learning Pipeline
Train the classifiers and save metrics:
```bash
python train.py
```
This downloads the Kaggle dataset, processes the data, exports comparison graphs to `static/images/`, and dumps the best-performing model to `model.pkl`.

### 4. Deploy Model to Watson ML Cloud
Promote the model to your IBM Cloud deployment space:
```bash
python deploy_wml.py
```

### 5. Launch the Local Web Dashboards

You can launch either the Flask Web Dashboard or the Streamlit Interactive App:

* **Flask Dashboard**:
  ```bash
  python app.py
  ```
  Open **[http://127.0.0.1:5000](http://127.0.0.1:5000)** in your browser.

* **Streamlit App**:
  ```bash
  streamlit run streamlit_app.py
  ```
  Open **[http://localhost:8501](http://localhost:8501)** in your browser.

---

## 📊 Database Logging Schema

The system logs all evaluations into SQLite tables specified in `models.py`:
* **`Users`**: Holds system analysts accounts.
* **`Applicant_Details`**: Logs applicant demographic details (Income, Education, Housing, Age, etc.).
* **`Credit_History`**: Records past-due loan durations and balances.
* **`ML_Model`**: Registers model algorithm, accuracy, and file paths.
* **`Approval_Prediction`**: Records final decision (Approved/Rejected), risk categories, and timestamp.

---

## 💻 Core Code Snippets & Implementation Details

Below are the core technical building blocks of the Credit Card Approval Prediction System.

### 1. Machine Learning Pipeline (`train.py`)
Trains four classifiers (Logistic Regression, Random Forest, Decision Tree, Gradient Boosting) using an 80/20 train-test split, standardizes features, and exports the best-performing model to `model.pkl`:
```python
# train.py: Split, Scale and Train Loop
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# 80/20 Train-Test Split on Balanced Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_res, y_res, test_size=0.2, random_state=42, stratify=y_res
)

# Standardize Numeric Columns
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train Classifier
model = LogisticRegression(max_iter=1000)
model.fit(X_train_scaled, y_train)

# Save best model to disk
import pickle
with open("model.pkl", "wb") as f:
    pickle.dump({"model": model, "scaler": scaler}, f)
```

### 2. Live IBM Watson ML REST Client (`streamlit_app.py` / `app.py`)
To avoid heavy SDK dependencies on Streamlit Cloud, the scoring pipeline authenticates via IBM Cloud IAM OAuth and scores applications via live REST endpoints:
```python
# streamlit_app.py: REST authentication & scoring payload
import requests

# 1. Fetch OAuth Access Token
token_url = "https://iam.cloud.ibm.com/identity/token"
token_headers = { "Content-Type": "application/x-www-form-urlencoded" }
token_data = f"grant_type=urn:ibm:params:oauth:grant-type:apikey&apikey={apikey}"
token_response = requests.post(token_url, headers=token_headers, data=token_data, timeout=10)
token = token_response.json()["access_token"]

# 2. Score Applicant Profile against London Deployment
scoring_url = f"{wml_url}/ml/v4/deployments/019f3715-1dbb-71b7-8809-c5fdf0338ac3/predictions?version=2021-05-01"
scoring_headers = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {token}"
}
payload = {
    "input_data": [{
        "fields": ["CODE_GENDER", "FLAG_OWN_CAR", "FLAG_OWN_REALTY", "AMT_INCOME_TOTAL", ...],
        "values": [input_vector]
    }]
}
scoring_response = requests.post(scoring_url, json=payload, headers=scoring_headers, timeout=10)
prediction = scoring_response.json()["predictions"][0]["values"][0][0]
```

### 3. SQLite Database Models (`models.py`)
All inputs and scoring outcomes are logged locally into SQLite. The data relationships are mapped using SQLAlchemy:
```python
# models.py: ORM Schema Definition
from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()

class ApplicantDetails(db.Model):
    __tablename__ = 'applicant__details'
    ApplicantID = db.Column(db.Integer, primary_key=True, autoincrement=True)
    Gender = db.Column(db.String(10))
    IncomeTotal = db.Column(db.Float)
    IncomeType = db.Column(db.String(50))
    # ...

class ApprovalPrediction(db.Model):
    __tablename__ = 'approval__prediction'
    PredictionID = db.Column(db.Integer, primary_key=True, autoincrement=True)
    ApplicantID = db.Column(db.Integer, db.ForeignKey('applicant__details.ApplicantID'))
    ApprovalResult = db.Column(db.String(50))
    RiskCategory = db.Column(db.String(20))
    DateCalculated = db.Column(db.DateTime)
```

### 4. Streamlit Hybrid Data Loading (`streamlit_app.py`)
Streamlit Cloud operates inside transient containers. To ensure calculations are visible immediately even if SQLite files are reset, a hybrid DB-session memory query is executed:
```python
# streamlit_app.py: Load from both local database and browser memory
def load_db_predictions():
    rows = []
    
    # 1. Query from SQLite
    if os.path.exists("instance/creditcard.db"):
        conn = sqlite3.connect("instance/creditcard.db")
        cursor = conn.cursor()
        cursor.execute("SELECT ... FROM approval__prediction ORDER BY PredictionID DESC")
        rows = cursor.fetchall()
        conn.close()
        
    # 2. Combine with Session State log
    session_rows = []
    if "history" in st.session_state:
        for idx, item in enumerate(st.session_state.history):
            temp_id = f"#{len(rows) + len(st.session_state.history) - idx}"
            session_rows.append((temp_id, item["Gender"], item["Income Type"], ...))
            
    return session_rows + rows
```
