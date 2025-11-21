import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import subprocess
import sys

MODEL_DIR = 'models'
MODEL_PATH = os.path.join(MODEL_DIR, 'churn_model.joblib')
SCALER_PATH = os.path.join(MODEL_DIR, 'scaler.joblib')
COLUMNS_PATH = os.path.join(MODEL_DIR, 'training_columns.joblib')
DATA_CSV = 'Telco_customer_churn2.csv'


def train_model():
    # Run the training script to generate model artifacts
    try:
        completed = subprocess.run([sys.executable, 'churn2.py'], check=True, capture_output=True, text=True)
        return True, completed.stdout
    except subprocess.CalledProcessError as e:
        return False, e.stderr


def load_artifacts():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    training_columns = joblib.load(COLUMNS_PATH)
    return model, scaler, training_columns


def preprocess_single(input_raw, training_columns):
    # input_raw: DataFrame with same raw columns as X before encoding
    categorical_features = input_raw.select_dtypes(include=['object']).columns.tolist()
    encoded = pd.get_dummies(input_raw, columns=categorical_features, drop_first=True)
    # Reindex to match training columns
    encoded = encoded.reindex(columns=training_columns, fill_value=0)
    return encoded


def main():
    st.set_page_config(page_title='Telco Churn Predictor', layout='wide')
    st.title('Telco Customer Churn — Demo')

    # Ensure model artifacts exist
    if not (os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH) and os.path.exists(COLUMNS_PATH)):
        st.warning('Model artifacts not found. You need to train the model first.')
        if st.button('Train model now (runs churn2.py)'):
            with st.spinner('Training model — this may take a minute...'):
                ok, output = train_model()
            if ok:
                st.success('Training finished — artifacts saved to `models/`')
            else:
                st.error('Training failed — see output below')
                st.code(output)
        st.info('Or run `python churn2.py` in the project folder to train the model.')
        st.stop()

    model, scaler, training_columns = load_artifacts()

    # Load sample data to populate input defaults
    if os.path.exists(DATA_CSV):
        raw_df = pd.read_csv(DATA_CSV)
    else:
        raw_df = None

    # Reconstruct preprocessing to get raw feature names
    # Use the same columns list used in churn2.py
    columns_to_keep = [
        'Gender', 'Senior Citizen', 'Partner', 'Dependents', 'Tenure Months',
        'Phone Service', 'Multiple Lines', 'Internet Service', 'Online Security',
        'Online Backup', 'Device Protection', 'Tech Support', 'Streaming TV',
        'Streaming Movies', 'Contract', 'Paperless Billing', 'Payment Method',
        'Monthly Charges', 'Total Charges', 'Churn Value'
    ]

    st.sidebar.header('Input Options')
    mode = st.sidebar.radio('Mode', ['Single prediction', 'Batch CSV upload'])

    if mode == 'Batch CSV upload':
        uploaded = st.sidebar.file_uploader('Upload CSV with original columns', type=['csv'])
        if uploaded is not None:
            df = pd.read_csv(uploaded)
            st.write('Preview uploaded data')
            st.dataframe(df.head())
            # Attempt to preprocess and predict
            # Apply same cleaning as churn2.py
            df = df[columns_to_keep].copy()
            df.columns = df.columns.str.replace(' ', '_').str.lower()
            df = df.rename(columns={'tenure_months': 'tenure', 'monthly_charges': 'monthlycharges','total_charges':'totalcharges','churn_value':'churn'})
            df['totalcharges'] = pd.to_numeric(df['totalcharges'], errors='coerce')
            df.dropna(subset=['totalcharges'], inplace=True)
            X_raw = df.drop('churn', axis=1)
            categorical_features = X_raw.select_dtypes(include=['object']).columns.tolist()
            X_encoded = pd.get_dummies(X_raw, columns=categorical_features, drop_first=True)
            X_encoded = X_encoded.reindex(columns=training_columns, fill_value=0)
            numerical_cols = ['tenure', 'monthlycharges', 'totalcharges']
            X_encoded[numerical_cols] = scaler.transform(X_encoded[numerical_cols])
            preds = model.predict(X_encoded)
            probs = model.predict_proba(X_encoded)[:, 1]
            out = df.copy()
            out['churn_pred'] = preds
            out['churn_prob'] = probs
            st.write('Predictions')
            st.dataframe(out.head())
            csv = out.to_csv(index=False).encode('utf-8')
            st.download_button('Download predictions CSV', data=csv, file_name='predictions.csv')
        else:
            st.info('Upload a CSV file exported from your dataset with original column names.')

    else:
        st.sidebar.header('Customer Inputs')
        # Build input form using raw feature names
        # Prepare defaults from raw_df if available
        def mode_default(col, kind='cat'):
            if raw_df is None:
                if kind=='num':
                    return 0
                return ''
            vals = raw_df[col].dropna()
            if kind=='num':
                vals = pd.to_numeric(vals, errors='coerce').dropna()
                return vals.median() if len(vals) > 0 else 0
            else:
                return vals.mode().iloc[0] if len(vals.mode()) > 0 else ''

        with st.form('input_form'):
            col1, col2, col3 = st.columns(3)
            with col1:
                gender = st.selectbox('Gender', options=raw_df['Gender'].dropna().unique() if raw_df is not None else ['Male','Female'], index=0)
                senior = st.selectbox('Senior Citizen', options=raw_df['Senior Citizen'].dropna().unique() if raw_df is not None else [0,1], index=0)
                partner = st.selectbox('Partner', options=raw_df['Partner'].dropna().unique() if raw_df is not None else ['Yes','No'], index=0)
                dependents = st.selectbox('Dependents', options=raw_df['Dependents'].dropna().unique() if raw_df is not None else ['Yes','No'], index=0)
                tenure = st.number_input('Tenure (months)', min_value=0, max_value=240, value=int(mode_default('Tenure Months','num')))
            with col2:
                phoneservice = st.selectbox('Phone Service', options=raw_df['Phone Service'].dropna().unique() if raw_df is not None else ['Yes','No'], index=0)
                multiplelines = st.selectbox('Multiple Lines', options=raw_df['Multiple Lines'].dropna().unique() if raw_df is not None else ['No','Yes','No phone service'], index=0)
                internet = st.selectbox('Internet Service', options=raw_df['Internet Service'].dropna().unique() if raw_df is not None else ['DSL','Fiber optic','No'], index=0)
                onlinesec = st.selectbox('Online Security', options=raw_df['Online Security'].dropna().unique() if raw_df is not None else ['Yes','No','No internet service'], index=0)
                monthly = st.number_input('Monthly Charges', min_value=0.0, value=float(mode_default('Monthly Charges','num')))
            with col3:
                onlineb = st.selectbox('Online Backup', options=raw_df['Online Backup'].dropna().unique() if raw_df is not None else ['Yes','No','No internet service'], index=0)
                device = st.selectbox('Device Protection', options=raw_df['Device Protection'].dropna().unique() if raw_df is not None else ['Yes','No','No internet service'], index=0)
                tech = st.selectbox('Tech Support', options=raw_df['Tech Support'].dropna().unique() if raw_df is not None else ['Yes','No','No internet service'], index=0)
                streamingtv = st.selectbox('Streaming TV', options=raw_df['Streaming TV'].dropna().unique() if raw_df is not None else ['Yes','No','No internet service'], index=0)
                total = st.number_input('Total Charges', min_value=0.0, value=float(mode_default('Total Charges','num')))

            contract = st.selectbox('Contract', options=raw_df['Contract'].dropna().unique() if raw_df is not None else ['Month-to-month','One year','Two year'], index=0)
            paperless = st.selectbox('Paperless Billing', options=raw_df['Paperless Billing'].dropna().unique() if raw_df is not None else ['Yes','No'], index=0)
            payment = st.selectbox('Payment Method', options=raw_df['Payment Method'].dropna().unique() if raw_df is not None else ['Electronic check','Mailed check','Bank transfer (automatic)','Credit card (automatic)'], index=0)

            submitted = st.form_submit_button('Predict churn')

        if submitted:
            # build a raw input DataFrame using same preprocessing in churn2.py
            raw_input = pd.DataFrame([{
                'Gender': gender,
                'Senior Citizen': senior,
                'Partner': partner,
                'Dependents': dependents,
                'Tenure Months': tenure,
                'Phone Service': phoneservice,
                'Multiple Lines': multiplelines,
                'Internet Service': internet,
                'Online Security': onlinesec,
                'Online Backup': onlineb,
                'Device Protection': device,
                'Tech Support': tech,
                'Streaming TV': streamingtv,
                'Streaming Movies': 'No',
                'Contract': contract,
                'Paperless Billing': paperless,
                'Payment Method': payment,
                'Monthly Charges': monthly,
                'Total Charges': total,
                'Churn Value': 0
            }])

            # Align with churn2.py preprocessing
            raw_input.columns = raw_input.columns.str.replace(' ', '_').str.lower()
            raw_input = raw_input.rename(columns={'tenure_months': 'tenure', 'monthly_charges': 'monthlycharges','total_charges':'totalcharges','churn_value':'churn'})
            raw_input['totalcharges'] = pd.to_numeric(raw_input['totalcharges'], errors='coerce')

            X_encoded = preprocess_single(raw_input.drop('churn', axis=1), training_columns)
            numerical_cols = ['tenure', 'monthlycharges', 'totalcharges']
            X_encoded[numerical_cols] = scaler.transform(X_encoded[numerical_cols])

            pred = model.predict(X_encoded)[0]
            prob = model.predict_proba(X_encoded)[0, 1]

            st.subheader('Prediction')
            st.write('Churn prediction (1 = will churn, 0 = will not churn)')
            st.metric('Churn (0/1)', int(pred), delta=f'{prob:.2%} churn probability')
            st.write('Probability of churn:')
            st.progress(int(prob * 100))


if __name__ == '__main__':
    main()
