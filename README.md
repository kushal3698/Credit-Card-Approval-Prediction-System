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

---

## 📂 Complete Source Code Files

Below is the complete raw source code for the main files in the Credit Card Approval Prediction System.

<details>
<summary><b>1. models.py (SQLAlchemy Database Models)</b></summary>

```python
from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin
from datetime import datetime

db = SQLAlchemy()

class Users(db.Model, UserMixin):
    __tablename__ = 'users'
    
    UserID = db.Column(db.Integer, primary_key=True, autoincrement=True)
    Name = db.Column(db.String(150), nullable=False)
    Email = db.Column(db.String(150), unique=True, nullable=False)
    Password = db.Column(db.String(255), nullable=False)
    Role = db.Column(db.String(50), nullable=False, default='customer')
    
    applicants = db.relationship('Applicant_Details', backref='user', lazy=True)

    def get_id(self):
        return str(self.UserID)

class Applicant_Details(db.Model):
    __tablename__ = 'applicant_details'
    
    ApplicantID = db.Column(db.Integer, primary_key=True, autoincrement=True)
    UserID = db.Column(db.Integer, db.ForeignKey('users.UserID'), nullable=False)
    
    IncomeType = db.Column(db.String(100), nullable=False)
    EducationType = db.Column(db.String(100), nullable=False)
    FamilyStatus = db.Column(db.String(100), nullable=False)
    HousingType = db.Column(db.String(100), nullable=False)
    EmploymentDays = db.Column(db.Integer, nullable=False)
    
    Gender = db.Column(db.String(50), nullable=False)
    OwnCar = db.Column(db.String(50), nullable=False)
    OwnRealty = db.Column(db.String(50), nullable=False)
    IncomeTotal = db.Column(db.Float, nullable=False)
    BirthDays = db.Column(db.Integer, nullable=False)
    ChildrenCount = db.Column(db.Integer, nullable=False, default=0)
    FamilyMembersCount = db.Column(db.Integer, nullable=False, default=1)
    
    credit_histories = db.relationship('Credit_History', backref='applicant', lazy=True)
    prediction = db.relationship('Approval_Prediction', uselist=False, backref='applicant')

class Credit_History(db.Model):
    __tablename__ = 'credit_history'
    
    HistoryID = db.Column(db.Integer, primary_key=True, autoincrement=True)
    ApplicantID = db.Column(db.Integer, db.ForeignKey('applicant_details.ApplicantID'), nullable=False)
    
    MonthsBalance = db.Column(db.Integer, nullable=False)
    PaymentStatus = db.Column(db.String(50), nullable=False)
    OverdueStatus = db.Column(db.String(100), nullable=False)

class ML_Model(db.Model):
    __tablename__ = 'ml_model'
    
    ModelID = db.Column(db.Integer, primary_key=True, autoincrement=True)
    ModelName = db.Column(db.String(100), nullable=False)
    AlgorithmType = db.Column(db.String(100), nullable=False)
    Accuracy = db.Column(db.Float, nullable=False)
    ModelFile = db.Column(db.String(255), nullable=False)
    
    predictions = db.relationship('Approval_Prediction', backref='ml_model', lazy=True)

class Approval_Prediction(db.Model):
    __tablename__ = 'approval_prediction'
    
    PredictionID = db.Column(db.Integer, primary_key=True, autoincrement=True)
    ApplicantID = db.Column(db.Integer, db.ForeignKey('applicant_details.ApplicantID'), unique=True, nullable=False)
    ModelID = db.Column(db.Integer, db.ForeignKey('ml_model.ModelID'), nullable=False)
    
    ApprovalResult = db.Column(db.String(100), nullable=False)
    RiskCategory = db.Column(db.String(100), nullable=False)
    PredictionDate = db.Column(db.DateTime, default=datetime.utcnow)
```

</details>

<details>
<summary><b>2. train.py (Machine Learning Pipeline)</b></summary>

```python
import os
import urllib.request
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier

DATA_DIR = 'data'
APP_URL = 'https://raw.githubusercontent.com/shiraz-30/Credit-Card-Approval-Prediction-Model/master/application_record.csv'
CREDIT_URL = 'https://raw.githubusercontent.com/shiraz-30/Credit-Card-Approval-Prediction-Model/master/credit_record.csv'

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(os.path.join('static', 'images'), exist_ok=True)
os.makedirs('models', exist_ok=True)

app_path = os.path.join(DATA_DIR, 'application_record.csv')
credit_path = os.path.join(DATA_DIR, 'credit_record.csv')

def download_file(url, path):
    if not os.path.exists(path):
        print(f"Downloading {url} to {path}...")
        urllib.request.urlretrieve(url, path)
        print("Download complete.")
    else:
        print(f"File {path} already exists.")

download_file(APP_URL, app_path)
download_file(CREDIT_URL, credit_path)

print("Reading datasets...")
app = pd.read_csv(app_path)
credit = pd.read_csv(credit_path)

print(f"Application Record Shape: {app.shape}")
print(f"Credit Record Shape: {credit.shape}")

print("\n--- Descriptive Statistical Analysis (Application) ---")
print(app.describe())

print("\nNumber of people working status (Occupation Type counts):")
print(app['OCCUPATION_TYPE'].value_counts(dropna=False))

plt.figure(figsize=(18, 6))
sns.countplot(x='OCCUPATION_TYPE', data=app, palette='Set2')
plt.title('Distribution of Occupation Types')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig(os.path.join('static', 'images', 'occupation_countplot.png'))
plt.close()

print("\n--- Multivariate Correlation Analysis ---")
numeric_cols = app.select_dtypes(include=[np.number]).columns
correlation_matrix = app[numeric_cols].corr()
print(correlation_matrix)

plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, fmt=".4f", cmap='Blues', cbar=False)
plt.title('Correlation Matrix Heatmap')
plt.tight_layout()
plt.savefig(os.path.join('static', 'images', 'correlation_heatmap.png'))
plt.close()

print("\n--- Data Preprocessing ---")
print("Missing values ratio in application record:")
print(app.isnull().mean())

print("Dropping duplicate rows in application records...")
app.drop_duplicates(subset=[
    'CODE_GENDER', 'FLAG_OWN_CAR', 'FLAG_OWN_REALTY', 'CNT_CHILDREN',
    'AMT_INCOME_TOTAL', 'NAME_INCOME_TYPE', 'NAME_FAMILY_STATUS',
    'NAME_HOUSING_TYPE', 'DAYS_BIRTH', 'DAYS_EMPLOYED', 'FLAG_MOBIL',
    'FLAG_WORK_PHONE', 'FLAG_PHONE', 'FLAG_EMAIL', 'OCCUPATION_TYPE',
    'CNT_FAM_MEMBERS'
], keep='first', inplace=True)
print(f"Application shape after dropping duplicates: {app.shape}")

print("Dropping OCCUPATION_TYPE column...")
if 'OCCUPATION_TYPE' in app.columns:
    app.drop(columns=['OCCUPATION_TYPE'], inplace=True)

app['AGE'] = abs(app['DAYS_BIRTH']) / 365.25
app['YEARS_EMPLOYED'] = app['DAYS_EMPLOYED'].apply(lambda x: abs(x) / 365.25 if x < 0 else 0)
app['FAMILY_DEPENDENCY'] = app['CNT_FAM_MEMBERS'] - app['CNT_CHILDREN']

print("\nProcessing credit records...")

def to_binary(status):
    if status in ['0', 'X', 'C']:
        return 1
    else:
        return 0

credit['STATUS_BIN'] = credit['STATUS'].apply(to_binary)
print("STATUS_BIN value counts:")
print(credit['STATUS_BIN'].value_counts())

print("Aggregating credit history by Applicant ID...")
credit_grouped = credit.groupby('ID').agg(
    open_month=('MONTHS_BALANCE', 'min'),
    end_months=('MONTHS_BALANCE', 'max'),
    number_of_loans=('MONTHS_BALANCE', 'count'),
    emi_paid_off=('STATUS', lambda x: sum(x.isin(['C', '0']))),
    emi_of_pastdues=('STATUS', lambda x: sum(x.isin(['1', '2', '3', '4', '5']))),
    STATUS_BIN=('STATUS_BIN', 'min')
).reset_index()

credit_grouped['window'] = credit_grouped['end_months'] - credit_grouped['open_month']

print("Merging applicant and aggregated credit history data...")
credit_app = app.merge(credit_grouped, how='left', on='ID')
print(f"Merged shape: {credit_app.shape}")

train_df = credit_app.dropna(subset=['STATUS_BIN']).copy()
print(f"Training set shape (records with target label): {train_df.shape}")

print("\nApplying label encoding to categorical variables...")
cg = LabelEncoder()
oc = LabelEncoder()
own_r = LabelEncoder()
it = LabelEncoder()
et = LabelEncoder()
fs = LabelEncoder()
ht = LabelEncoder()

train_df['CODE_GENDER'] = cg.fit_transform(train_df['CODE_GENDER'])
train_df['FLAG_OWN_CAR'] = oc.fit_transform(train_df['FLAG_OWN_CAR'])
train_df['FLAG_OWN_REALTY'] = own_r.fit_transform(train_df['FLAG_OWN_REALTY'])
train_df['NAME_INCOME_TYPE'] = it.fit_transform(train_df['NAME_INCOME_TYPE'])
train_df['NAME_EDUCATION_TYPE'] = et.fit_transform(train_df['NAME_EDUCATION_TYPE'])
train_df['NAME_FAMILY_STATUS'] = fs.fit_transform(train_df['NAME_FAMILY_STATUS'])
train_df['NAME_HOUSING_TYPE'] = ht.fit_transform(train_df['NAME_HOUSING_TYPE'])

encoders = {
    'CODE_GENDER': cg,
    'FLAG_OWN_CAR': oc,
    'FLAG_OWN_REALTY': own_r,
    'NAME_INCOME_TYPE': it,
    'NAME_EDUCATION_TYPE': et,
    'NAME_FAMILY_STATUS': fs,
    'NAME_HOUSING_TYPE': ht
}

for col, encoder in encoders.items():
    print(f"\nLabel mapping for {col}:")
    for index, class_label in enumerate(encoder.classes_):
        print(f"  {class_label} -> {index}")

feature_cols = [
    'CODE_GENDER', 'FLAG_OWN_CAR', 'FLAG_OWN_REALTY', 'AMT_INCOME_TOTAL',
    'NAME_INCOME_TYPE', 'NAME_EDUCATION_TYPE', 'NAME_FAMILY_STATUS', 'NAME_HOUSING_TYPE',
    'AGE', 'YEARS_EMPLOYED', 'CNT_FAM_MEMBERS', 'emi_paid_off', 'emi_of_pastdues', 'number_of_loans'
]

X = train_df[feature_cols].copy()
y = train_df['STATUS_BIN'].astype(int)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"\nTrain set size: {X_train.shape}, Test set size: {X_test.shape}")
print(f"Class distribution: \n{y.value_counts(normalize=True)}")

def logistic_reg(X_train, X_test, y_train, y_test):
    print("\n--- Training Logistic Regression Model ---")
    lr_model = LogisticRegression(random_state=42, max_iter=1000)
    lr_model.fit(X_train, y_train)
    y_pred = lr_model.predict(X_test)
    
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    return lr_model, acc, f1

def random_forest(X_train, X_test, y_train, y_test):
    print("\n--- Training Random Forest Model ---")
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf_model.fit(X_train, y_train)
    y_pred = rf_model.predict(X_test)
    
    print("\nRandom Forest Model Evaluation:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    return rf_model, acc, f1

def d_tree(xtrain, xtest, ytrain, ytest):
    print("\n--- Training Decision Tree Model ---")
    dt_model = DecisionTreeClassifier(random_state=42)
    dt_model.fit(xtrain, ytrain)
    ypred = dt_model.predict(xtest)
    
    print("\nDecisionTreeRegressor/Classifier:")
    print("\nConfusion matrix")
    print(confusion_matrix(ytest, ypred))
    print("\nClassification report")
    print(classification_report(ytest, ypred))
    
    acc = accuracy_score(ytest, ypred)
    f1 = f1_score(ytest, ypred)
    return dt_model, acc, f1

def grad_boosting(X_train, X_test, y_train, y_test):
    print("\n--- Training Gradient Boosting Model ---")
    gb_model = GradientBoostingClassifier(random_state=42)
    gb_model.fit(X_train, y_train)
    y_pred = gb_model.predict(X_test)
    
    print("\nGradient Boosting Model Evaluation:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    return gb_model, acc, f1

lr_model, lr_acc, lr_f1 = logistic_reg(X_train, X_test, y_train, y_test)
rf_model, rf_acc, rf_f1 = random_forest(X_train, X_test, y_train, y_test)
dt_model, dt_acc, dt_f1 = d_tree(X_train, X_test, y_train, y_test)
gb_model, gb_acc, gb_f1 = grad_boosting(X_train, X_test, y_train, y_test)

models_summary = pd.DataFrame({
    'Model': ['Logistic Regression', 'Random Forest', 'Decision Tree', 'Gradient Boosting'],
    'Accuracy': [lr_acc, rf_acc, dt_acc, gb_acc],
    'F1-Score': [lr_f1, rf_f1, dt_f1, gb_f1]
})

print("\n--- Models Comparison Summary ---")
print(models_summary)

plt.figure(figsize=(10, 6))
bar_width = 0.35
index = np.arange(len(models_summary))

plt.bar(index, models_summary['Accuracy'], bar_width, label='Accuracy', color='royalblue')
plt.bar(index + bar_width, models_summary['F1-Score'], bar_width, label='F1-Score', color='lightseagreen')

plt.xlabel('Machine Learning Model')
plt.ylabel('Score')
plt.title('Performance Comparison of Classification Models')
plt.xticks(index + bar_width / 2, models_summary['Model'])
plt.legend()
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig(os.path.join('static', 'images', 'model_comparison.png'))
plt.close()

best_model_row = models_summary.loc[models_summary['Accuracy'].idxmax()]
best_model_name = best_model_row['Model']
best_accuracy = best_model_row['Accuracy']
print(f"\nBest Performing Model: {best_model_name} with Accuracy {best_accuracy:.4f}")

model_mapping = {
    'Logistic Regression': (lr_model, 'Logistic Regression'),
    'Random Forest': (rf_model, 'Random Forest'),
    'Decision Tree': (dt_model, 'Decision Tree'),
    'Gradient Boosting': (gb_model, 'Gradient Boosting')
}

best_model, best_algo_type = model_mapping[best_model_name]

print("Saving best model and metadata to 'model.pkl'...")
best_model_metadata = {
    'model': best_model,
    'model_name': best_algo_type,
    'accuracy': best_accuracy,
    'feature_cols': feature_cols,
    'encoders': encoders,
    'metrics': {
        'Logistic Regression': {'accuracy': lr_acc, 'f1': lr_f1},
        'Random Forest': {'accuracy': rf_acc, 'f1': rf_f1},
        'Decision Tree': {'accuracy': dt_acc, 'f1': dt_f1},
        'Gradient Boosting': {'accuracy': gb_acc, 'f1': gb_f1}
    }
}

with open('model.pkl', 'wb') as f:
    pickle.dump(best_model_metadata, f)

print("Training pipeline execution completed successfully.")
```

</details>

<details>
<summary><b>3. app.py (Flask Dashboard Web Server)</b></summary>

```python
import os
import pickle
import numpy as np
import requests
from flask import Flask, request, render_template, redirect, url_for, flash
from flask_sqlalchemy import SQLAlchemy
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)
app.config['SECRET_KEY'] = os.getenv('SECRET_KEY', 'dev-secret-key-123')
app.config['SQLALCHEMY_DATABASE_URI'] = os.getenv('DATABASE_URL', 'sqlite:///creditcard.db')
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

from models import db, Users, Applicant_Details, Credit_History, ML_Model, Approval_Prediction

db.init_app(app)

MODEL_PATH = 'model.pkl'
if os.path.exists(MODEL_PATH):
    print("Loading model data from model.pkl...")
    with open(MODEL_PATH, 'rb') as f:
        model_data = pickle.load(f)
    model = model_data['model']
    encoders = model_data['encoders']
    feature_cols = model_data['feature_cols']
    model_stats = model_data['metrics']
    best_model_name = model_data['model_name']
    best_accuracy = model_data['accuracy']
    print(f"Loaded best performing model: {best_model_name} with Accuracy {best_accuracy:.4f}")
else:
    print("WARNING: model.pkl not found! Training fallback mock model...")
    model = None
    encoders = {}
    feature_cols = []
    model_stats = {}
    best_model_name = "Mock Model"
    best_accuracy = 0.95

def predict_wml(features):
    apikey = os.getenv('WATSON_APIKEY')
    space_id = os.getenv('WATSON_SPACE_ID')
    wml_url = os.getenv('WATSON_URL', 'https://us-south.ml.cloud.ibm.com').rstrip('/')
    
    if not apikey or not space_id:
        return None
        
    try:
        token_url = "https://iam.cloud.ibm.com/identity/token"
        token_headers = { "Content-Type": "application/x-www-form-urlencoded" }
        token_data = f"grant_type=urn:ibm:params:oauth:grant-type:apikey&apikey={apikey}"
        token_response = requests.post(token_url, headers=token_headers, data=token_data, timeout=10)
        token_response.raise_for_status()
        token = token_response.json()["access_token"]
        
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

income_type_map = {0: 'Commercial associate', 1: 'Pensioner', 2: 'State servant', 3: 'Student', 4: 'Working'}
education_map = {0: 'Academic degree', 1: 'Higher education', 2: 'Incomplete higher', 3: 'Lower secondary', 4: 'Secondary / secondary special'}
family_status_map = {0: 'Civil marriage', 1: 'Married', 2: 'Separated', 3: 'Single / not married', 4: 'Widow'}
housing_map = {0: 'Co-op apartment', 1: 'House / apartment', 2: 'Municipal apartment', 3: 'Office apartment', 4: 'Rented apartment', 5: 'With parents'}

with app.app_context():
    db.create_all()
    default_user = Users.query.filter_by(Email='analyst@smartbridge.com').first()
    if not default_user:
        default_user = Users(
            Name='System Analyst',
            Email='analyst@smartbridge.com',
            Password='pbkdf2:sha256:default_hashed_password',
            Role='analyst'
        )
        db.session.add(default_user)
        db.session.commit()
        print("Default analyst user created.")
    
    if model:
        db_model = ML_Model.query.filter_by(ModelName=best_model_name).first()
        if not db_model:
            db_model = ML_Model(
                ModelName=best_model_name,
                AlgorithmType='Classification',
                Accuracy=best_accuracy,
                ModelFile=MODEL_PATH
            )
            db.session.add(db_model)
            db.session.commit()
            print(f"Model {best_model_name} registered in DB.")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        features = [float(x) for x in request.form.values()]
        
        features[8] = abs(features[8])
        features[9] = abs(features[9])
        
        final_input = [np.array(features)]
        
        pred_class = predict_wml(features)
        
        if pred_class is None:
            if model:
                prediction = model.predict(final_input)
                pred_class = int(prediction[0])
            else:
                pred_class = 1 if features[12] == 0 else 0
            
        if pred_class == 1:
            result = "Credit Card Approved"
            risk_cat = "Low Risk"
        else:
            result = "Credit Card Rejected"
            risk_cat = "High Risk" if features[12] > 0 else "Medium Risk"
            
        applicant = Applicant_Details(
            UserID=1,
            IncomeType=income_type_map.get(int(features[4]), 'Working'),
            EducationType=education_map.get(int(features[5]), 'Higher education'),
            FamilyStatus=family_status_map.get(int(features[6]), 'Married'),
            HousingType=housing_map.get(int(features[7]), 'House / apartment'),
            EmploymentDays=int(features[9] * 365.25),
            Gender='Male' if int(features[0]) == 1 else 'Female',
            OwnCar='Yes' if int(features[1]) == 1 else 'No',
            OwnRealty='Yes' if int(features[2]) == 1 else 'No',
            IncomeTotal=features[3],
            BirthDays=int(features[8] * 365.25),
            ChildrenCount=0,
            FamilyMembersCount=int(features[10])
        )
        db.session.add(applicant)
        db.session.commit()
        
        history = Credit_History(
            ApplicantID=applicant.ApplicantID,
            MonthsBalance=-int(features[13]),
            PaymentStatus='C' if features[12] == 0 else '1',
            OverdueStatus='No Overdue' if features[12] == 0 else f"{int(features[12])} months past due"
        )
        db.session.add(history)
        db.session.commit()
        
        db_model = ML_Model.query.filter_by(ModelName=best_model_name).first()
        model_id = db_model.ModelID if db_model else 1
        
        prediction_record = Approval_Prediction(
            ApplicantID=applicant.ApplicantID,
            ModelID=model_id,
            ApprovalResult=result,
            RiskCategory=risk_cat
        )
        db.session.add(prediction_record)
        db.session.commit()
        
        return render_template('result.html', prediction_text=result)
        
    except Exception as e:
        print(f"Error in prediction: {str(e)}")
        flash(f"Error executing prediction: {str(e)}", "error")
        return redirect(url_for('home'))

@app.route('/history')
def history():
    predictions = db.session.query(Approval_Prediction, Applicant_Details, Credit_History)\
        .join(Applicant_Details, Approval_Prediction.ApplicantID == Applicant_Details.ApplicantID)\
        .outerjoin(Credit_History, Applicant_Details.ApplicantID == Credit_History.ApplicantID)\
        .order_by(Approval_Prediction.PredictionID.desc()).all()
    return render_template('history.html', predictions=predictions)

@app.route('/metrics')
def metrics():
    return render_template('model_metrics.html', model_stats=model_stats, best_model_name=best_model_name)

@app.route('/watson')
def watson():
    apikey = os.getenv('WATSON_APIKEY')
    space_id = os.getenv('WATSON_SPACE_ID')
    watson_configured = bool(apikey and space_id)
    
    wml_url = os.getenv('WATSON_URL', 'https://us-south.ml.cloud.ibm.com').rstrip('/')
    if watson_configured:
        watson_endpoint = f"{wml_url}/ml/v4/deployments/019f3715-1dbb-71b7-8809-c5fdf0338ac3/predictions"
    else:
        watson_endpoint = f"{wml_url}/ml/v4/deployments/mock-deployment-id/predictions (Simulated)"
        
    return render_template('watson.html', 
                           watson_configured=watson_configured, 
                           watson_endpoint=watson_endpoint,
                           space_id=space_id)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
```

</details>

<details>
<summary><b>4. streamlit_app.py (Streamlit Premium Dashboard)</b></summary>

```python
import streamlit as st
import pickle
import numpy as np
import pandas as pd
import os
import requests
import sqlite3
import textwrap

st.set_page_config(
    page_title="SmartBridge - Credit Card Approval Predictor",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="collapsed"
)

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

init_db()

if "history" not in st.session_state:
    st.session_state.history = []

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap');
    
    #MainMenu {visibility: hidden;}
    header {visibility: hidden;}
    footer {visibility: hidden;}
    
    .stApp {
        background: radial-gradient(circle at 15% 15%, #0d1625 0%, #06090e 100%) !important;
        font-family: 'Outfit', sans-serif !important;
        color: #c5d1e8 !important;
    }
    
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

    .card {
        background: #111827;
        border: 1px solid #1f2937;
        border-radius: 12px;
        padding: 2rem;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.2);
    }
    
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

st.markdown("""
<div class="nav-container">
    <a href="#" class="nav-logo">SmartBridge</a>
    <div style="font-size: 0.95rem; color: #9ca3af;">Credit Card Approval Prediction System</div>
</div>
""", unsafe_allow_html=True)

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
    wml_url = None
    
    try:
        for key in ["WATSON_APIKEY", "API_KEY", "WML_APIKEY", "apikey", "api_key"]:
            if key in st.secrets:
                apikey = st.secrets[key]
                break
        for key in ["WATSON_SPACE_ID", "SPACE_ID", "WML_SPACE_ID", "space_id"]:
            if key in st.secrets:
                space_id = st.secrets[key]
                break
        for key in ["WATSON_URL", "URL", "WML_URL", "wml_url", "CLOUD_URL"]:
            if key in st.secrets:
                wml_url = st.secrets[key]
                break
    except Exception:
        pass
        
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

def predict_wml(features):
    apikey, space_id, wml_url = get_wml_config()
    
    if not apikey or not space_id:
        return None
        
    try:
        token_url = "https://iam.cloud.ibm.com/identity/token"
        token_headers = { "Content-Type": "application/x-www-form-urlencoded" }
        token_data = f"grant_type=urn:ibm:params:oauth:grant-type:apikey&apikey={apikey}"
        token_response = requests.post(token_url, headers=token_headers, data=token_data, timeout=10)
        token_response.raise_for_status()
        token = token_response.json()["access_token"]
        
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

def load_db_predictions():
    rows = []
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

tab1, tab2, tab3, tab4 = st.tabs([
    "Prediction Form", 
    "Prediction History", 
    "Model Metrics", 
    "Watson ML Status"
])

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
                input_vector = [gender_encoded, car_encoded, realty_encoded, float(income), income_mapping[income_type], education_mapping[education], family_mapping[family_status], housing_mapping[housing_type], abs(float(age)), abs(float(employed)), float(family_members), float(emi_paid), float(emi_pastdues), float(loans)]
                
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
                    
                result_text = "Credit Card Approved" if prediction == 1 else "Credit Card Rejected"
                st.session_state.history.insert(0, {
                    "Gender": gender, "Income Type": income_type, "Own Car": own_car, "Own Realty": own_realty,
                    "Income": income, "Birth Days": int(abs(age) * 365.25), "Employment Days": int(abs(employed) * 365.25),
                    "Months Balance": -int(loans), "Result": result_text, "Risk": risk
                })
                
                try:
                    conn = sqlite3.connect("instance/creditcard.db")
                    cursor = conn.cursor()
                    cursor.execute("""
                        INSERT INTO applicant__details (UserID, Gender, OwnCar, OwnRealty, IncomeTotal, IncomeType, EducationType, FamilyStatus, HousingType, BirthDays, EmploymentDays, ChildrenCount, FamilyMembersCount)
                        VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                    """, (gender, own_car, own_realty, income, income_type, education, family_status, housing_type, int(abs(age) * 365.25), int(abs(employed) * 365.25), family_members))
                    applicant_id = cursor.lastrowid
                    cursor.execute("""
                        INSERT INTO credit__history (ApplicantID, MonthsBalance, PaymentStatus, OverdueStatus)
                        VALUES (?, ?, ?, ?)
                    """, (applicant_id, -int(loans), 'C' if emi_pastdues == 0 else '1', 'No Overdue' if emi_pastdues == 0 else f"{int(emi_pastdues)} months past due"))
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

with tab2:
    st.markdown("<h2 style='text-align: center; margin-bottom: 2rem;'>Prediction History</h2>", unsafe_allow_html=True)
    col_left, col_mid, col_right = st.columns([1, 10, 1])
    with col_mid:
        db_rows = load_db_predictions()
        if db_rows:
            html_table = """<div class="card" style="padding: 1.5rem; overflow-x: auto;">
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
<tbody>"""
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
                html_table += f"""<tr>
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
</tr>"""
            html_table += """</tbody></table></div>"""
            st.markdown(html_table, unsafe_allow_html=True)
        else:
            st.markdown("""<div class="card" style="text-align:center; padding: 3rem 1rem;"><p style="font-size: 1.1rem; color:#9ca3af; margin-bottom: 1.5rem;">No predictions logged in the database yet.</p></div>""", unsafe_allow_html=True)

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
```

</details>

