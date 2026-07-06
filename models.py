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
    Role = db.Column(db.String(50), nullable=False, default='customer') # 'analyst', 'compliance', 'customer'
    
    applicants = db.relationship('Applicant_Details', backref='user', lazy=True)

    def get_id(self):
        return str(self.UserID)

class Applicant_Details(db.Model):
    __tablename__ = 'applicant_details'
    
    ApplicantID = db.Column(db.Integer, primary_key=True, autoincrement=True)
    UserID = db.Column(db.Integer, db.ForeignKey('users.UserID'), nullable=False)
    
    # ERD core columns
    IncomeType = db.Column(db.String(100), nullable=False)
    EducationType = db.Column(db.String(100), nullable=False)
    FamilyStatus = db.Column(db.String(100), nullable=False)
    HousingType = db.Column(db.String(100), nullable=False)
    EmploymentDays = db.Column(db.Integer, nullable=False) # Store absolute or relative days
    
    # Demographic features needed for prediction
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
    
    ApprovalResult = db.Column(db.String(100), nullable=False) # 'Approved' or 'Rejected'
    RiskCategory = db.Column(db.String(100), nullable=False)    # 'Low Risk', 'Medium Risk', 'High Risk'
    PredictionDate = db.Column(db.DateTime, default=datetime.utcnow)
