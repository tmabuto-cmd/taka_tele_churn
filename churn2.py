import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler
import joblib
import os

# --- FIX: Use the uploaded file name ---
df = pd.read_csv(r"C:\Users\tmabu\OneDrive\Desktop\Telco_customer_churn2.csv")

# 1. Select core prediction features
columns_to_keep = [
    'Gender', 'Senior Citizen', 'Partner', 'Dependents', 'Tenure Months',
    'Phone Service', 'Multiple Lines', 'Internet Service', 'Online Security',
    'Online Backup', 'Device Protection', 'Tech Support', 'Streaming TV',
    'Streaming Movies', 'Contract', 'Paperless Billing', 'Payment Method',
    'Monthly Charges', 'Total Charges', 'Churn Value'
]
df = df[columns_to_keep]

# Standardize column names
df.columns = df.columns.str.replace(' ', '_').str.lower()
df = df.rename(columns={'tenure_months': 'tenure', 
                        'monthly_charges': 'monthlycharges', 
                        'total_charges': 'totalcharges', 
                        'churn_value': 'churn'})

# 2. Convert TotalCharges to numeric and handle missing values
df['totalcharges'] = pd.to_numeric(df['totalcharges'], errors='coerce')
df.dropna(subset=['totalcharges'], inplace=True)

# 3. Separate features (X) and target (y)
X = df.drop('churn', axis=1)
y = df['churn']

# 4. One-hot encode all categorical features
categorical_features = X.select_dtypes(include=['object']).columns
X_encoded = pd.get_dummies(X, columns=categorical_features, drop_first=True)

# 5. Split data
X_train, X_test, y_train, y_test = train_test_split(X_encoded, y, test_size=0.2, random_state=42)

# 6. Feature Scaling for numerical columns
numerical_cols = ['tenure', 'monthlycharges', 'totalcharges']
scaler = StandardScaler()
X_train[numerical_cols] = scaler.fit_transform(X_train[numerical_cols])
X_test[numerical_cols] = scaler.transform(X_test[numerical_cols])

# 7. Model Training (Logistic Regression)
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train, y_train)

# 8. Evaluation
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print(f"Accuracy Rate: {accuracy:.4f}")
print("Confusion Matrix:")
print(cm)

# Save trained artifacts for deployment
os.makedirs('models', exist_ok=True)
model_path = os.path.join('models', 'churn_model.joblib')
scaler_path = os.path.join('models', 'scaler.joblib')
columns_path = os.path.join('models', 'training_columns.joblib')

joblib.dump(model, model_path)
joblib.dump(scaler, scaler_path)
joblib.dump(X_train.columns.tolist(), columns_path)

print(f"Saved model to {model_path}")
print(f"Saved scaler to {scaler_path}")
print(f"Saved training columns to {columns_path}")

