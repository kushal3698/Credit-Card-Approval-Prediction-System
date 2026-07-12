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
