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

# Import db and models
from models import db, Users, Applicant_Details, Credit_History, ML_Model, Approval_Prediction

db.init_app(app)

# Load trained model and configuration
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
    # Mock fallback if model.pkl is missing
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

# Label index maps for logging readable values in DB
income_type_map = {0: 'Commercial associate', 1: 'Pensioner', 2: 'State servant', 3: 'Student', 4: 'Working'}
education_map = {0: 'Academic degree', 1: 'Higher education', 2: 'Incomplete higher', 3: 'Lower secondary', 4: 'Secondary / secondary special'}
family_status_map = {0: 'Civil marriage', 1: 'Married', 2: 'Separated', 3: 'Single / not married', 4: 'Widow'}
housing_map = {0: 'Co-op apartment', 1: 'House / apartment', 2: 'Municipal apartment', 3: 'Office apartment', 4: 'Rented apartment', 5: 'With parents'}

# Initialize database tables and inject defaults
with app.app_context():
    db.create_all()
    # Create default user for logging applicant details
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
    
    # Save the trained ML Model record in DB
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

# Home page
@app.route('/')
def home():
    return render_template('index.html')

# Prediction page
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get input values from form in order
        features = [float(x) for x in request.form.values()]
        
        # Ensure age and employment years are positive
        features[8] = abs(features[8])  # AGE
        features[9] = abs(features[9])  # YEARS_EMPLOYED
        
        # Convert input into array matching the shape expected by model (1, 14)
        final_input = [np.array(features)]
        
        # Predict result: Try IBM Cloud Watson ML first, fall back to local model if unavailable
        pred_class = predict_wml(features)
        
        if pred_class is None:
            if model:
                prediction = model.predict(final_input)
                pred_class = int(prediction[0])
            else:
                # Fallback mock decision rule
                pred_class = 1 if features[12] == 0 else 0
            
        # Display output text
        if pred_class == 1:
            result = "Credit Card Approved"
            risk_cat = "Low Risk"
        else:
            result = "Credit Card Rejected"
            risk_cat = "High Risk" if features[12] > 0 else "Medium Risk"
            
        # Log calculation details into the database schema
        # 1. Save applicant details
        applicant = Applicant_Details(
            UserID=1, # Default analyst user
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
        
        # 2. Save credit record representation
        history = Credit_History(
            ApplicantID=applicant.ApplicantID,
            MonthsBalance=-int(features[13]),
            PaymentStatus='C' if features[12] == 0 else '1',
            OverdueStatus='No Overdue' if features[12] == 0 else f"{int(features[12])} months past due"
        )
        db.session.add(history)
        db.session.commit()
        
        # 3. Save prediction result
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

# Prediction History page
@app.route('/history')
def history():
    predictions = db.session.query(Approval_Prediction, Applicant_Details, Credit_History)\
        .join(Applicant_Details, Approval_Prediction.ApplicantID == Applicant_Details.ApplicantID)\
        .outerjoin(Credit_History, Applicant_Details.ApplicantID == Credit_History.ApplicantID)\
        .order_by(Approval_Prediction.PredictionID.desc()).all()
    return render_template('history.html', predictions=predictions)

# Metrics page
@app.route('/metrics')
def metrics():
    return render_template('model_metrics.html', model_stats=model_stats, best_model_name=best_model_name)

# IBM Watson ML Status page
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
