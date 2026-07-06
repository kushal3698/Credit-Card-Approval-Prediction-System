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

# ----------------- Task 2.1: Dataset Collection -----------------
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

# ----------------- Task 2.2: Read & Explore Dataset -----------------
print("Reading datasets...")
app = pd.read_csv(app_path)
credit = pd.read_csv(credit_path)

print(f"Application Record Shape: {app.shape}")
print(f"Credit Record Shape: {credit.shape}")

# 1. Descriptive Statistical Analysis
print("\n--- Descriptive Statistical Analysis (Application) ---")
print(app.describe())

# 2. Univariate Analysis (Occupation Type)
print("\nNumber of people working status (Occupation Type counts):")
print(app['OCCUPATION_TYPE'].value_counts(dropna=False))

plt.figure(figsize=(18, 6))
sns.countplot(x='OCCUPATION_TYPE', data=app, palette='Set2')
plt.title('Distribution of Occupation Types')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig(os.path.join('static', 'images', 'occupation_countplot.png'))
plt.close()

# 3. Multivariate Analysis (Correlation Heatmap)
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

# ----------------- Task 2.3: Data Cleaning & Preprocessing -----------------
print("\n--- Data Preprocessing ---")
print("Missing values ratio in application record:")
print(app.isnull().mean())

# Drop duplicates using the specified subset
print("Dropping duplicate rows in application records...")
app.drop_duplicates(subset=[
    'CODE_GENDER', 'FLAG_OWN_CAR', 'FLAG_OWN_REALTY', 'CNT_CHILDREN',
    'AMT_INCOME_TOTAL', 'NAME_INCOME_TYPE', 'NAME_FAMILY_STATUS',
    'NAME_HOUSING_TYPE', 'DAYS_BIRTH', 'DAYS_EMPLOYED', 'FLAG_MOBIL',
    'FLAG_WORK_PHONE', 'FLAG_PHONE', 'FLAG_EMAIL', 'OCCUPATION_TYPE',
    'CNT_FAM_MEMBERS'
], keep='first', inplace=True)
print(f"Application shape after dropping duplicates: {app.shape}")

# Remove OCCUPATION_TYPE due to high missing values (30.5%)
print("Dropping OCCUPATION_TYPE column...")
if 'OCCUPATION_TYPE' in app.columns:
    app.drop(columns=['OCCUPATION_TYPE'], inplace=True)

# Convert negative DAYS_BIRTH and DAYS_EMPLOYED to positive years
app['AGE'] = abs(app['DAYS_BIRTH']) / 365.25
app['YEARS_EMPLOYED'] = app['DAYS_EMPLOYED'].apply(lambda x: abs(x) / 365.25 if x < 0 else 0)

# Create a combined dependency feature (representing family size/dependents)
app['FAMILY_DEPENDENCY'] = app['CNT_FAM_MEMBERS'] - app['CNT_CHILDREN']

# ----------------- Task 2.4: Feature Engineering on Credit Record -----------------
print("\nProcessing credit records...")

# Convert credit STATUS to binary STATUS_BIN
def to_binary(status):
    if status in ['0', 'X', 'C']:
        return 1  # Approved / Good client
    else:
        return 0  # Not Approved / Overdue or Bad debt

credit['STATUS_BIN'] = credit['STATUS'].apply(to_binary)
print("STATUS_BIN value counts:")
print(credit['STATUS_BIN'].value_counts())

# Group credit history by Applicant ID
print("Aggregating credit history by Applicant ID...")
credit_grouped = credit.groupby('ID').agg(
    open_month=('MONTHS_BALANCE', 'min'),
    end_months=('MONTHS_BALANCE', 'max'),
    number_of_loans=('MONTHS_BALANCE', 'count'),
    emi_paid_off=('STATUS', lambda x: sum(x.isin(['C', '0']))),
    emi_of_pastdues=('STATUS', lambda x: sum(x.isin(['1', '2', '3', '4', '5']))),
    STATUS_BIN=('STATUS_BIN', 'min')  # Target is 0 if any month is 0 (Not Approved), else 1
).reset_index()

credit_grouped['window'] = credit_grouped['end_months'] - credit_grouped['open_month']

# Merge datasets
print("Merging applicant and aggregated credit history data...")
credit_app = app.merge(credit_grouped, how='left', on='ID')
print(f"Merged shape: {credit_app.shape}")

# We only train the machine learning models on rows with credit history records (non-null STATUS_BIN)
train_df = credit_app.dropna(subset=['STATUS_BIN']).copy()
print(f"Training set shape (records with target label): {train_df.shape}")

# ----------------- Task 2.5: Handle Categorical Values (Label Encoding) -----------------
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

# Save Fitted Label Encoders
encoders = {
    'CODE_GENDER': cg,
    'FLAG_OWN_CAR': oc,
    'FLAG_OWN_REALTY': own_r,
    'NAME_INCOME_TYPE': it,
    'NAME_EDUCATION_TYPE': et,
    'NAME_FAMILY_STATUS': fs,
    'NAME_HOUSING_TYPE': ht
}

# Print the label encoder mappings for form integration
for col, encoder in encoders.items():
    print(f"\nLabel mapping for {col}:")
    for index, class_label in enumerate(encoder.classes_):
        print(f"  {class_label} -> {index}")

# Define features X and target y (matching the 14 form inputs structure)
feature_cols = [
    'CODE_GENDER', 'FLAG_OWN_CAR', 'FLAG_OWN_REALTY', 'AMT_INCOME_TOTAL',
    'NAME_INCOME_TYPE', 'NAME_EDUCATION_TYPE', 'NAME_FAMILY_STATUS', 'NAME_HOUSING_TYPE',
    'AGE', 'YEARS_EMPLOYED', 'CNT_FAM_MEMBERS', 'emi_paid_off', 'emi_of_pastdues', 'number_of_loans'
]

X = train_df[feature_cols].copy()
y = train_df['STATUS_BIN'].astype(int)

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"\nTrain set size: {X_train.shape}, Test set size: {X_test.shape}")
print(f"Class distribution: \n{y.value_counts(normalize=True)}")

# ----------------- Task 2.6: Model Training & Building -----------------

# 1. Logistic Regression Model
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

# 2. Random Forest Model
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

# 3. Decision Tree Model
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

# 4. Gradient Boosting Model (replaces XGBoost as per earlier import screen)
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

# Execute all models
lr_model, lr_acc, lr_f1 = logistic_reg(X_train, X_test, y_train, y_test)
rf_model, rf_acc, rf_f1 = random_forest(X_train, X_test, y_train, y_test)
dt_model, dt_acc, dt_f1 = d_tree(X_train, X_test, y_train, y_test)
gb_model, gb_acc, gb_f1 = grad_boosting(X_train, X_test, y_train, y_test)

# ----------------- Task 2.7: Compare and Save Best Model -----------------
models_summary = pd.DataFrame({
    'Model': ['Logistic Regression', 'Random Forest', 'Decision Tree', 'Gradient Boosting'],
    'Accuracy': [lr_acc, rf_acc, dt_acc, gb_acc],
    'F1-Score': [lr_f1, rf_f1, dt_f1, gb_f1]
})

print("\n--- Models Comparison Summary ---")
print(models_summary)

# Plot Model Comparison Chart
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

# Identify and save the best performing model (by Accuracy)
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

# Save best model and metadata to 'model.pkl' in the root folder (exactly as app.py loads it)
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
