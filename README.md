# Telco Churn Streamlit App

This workspace contains a churn prediction model and a Streamlit app to interact with it.

Files:
- `churn2.py` — training script. It trains a Logistic Regression model and saves artifacts to `models/`.
- `streamlit_app.py` — Streamlit UI for single and batch predictions.
- `Telco_customer_churn2.csv` — sample dataset (should be in the same folder).
- `requirements.txt` — Python dependencies.

Quick start

1. Create a virtual environment and install dependencies:

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1; pip install -r requirements.txt
```

2. Train the model (this will create `models/churn_model.joblib`, `models/scaler.joblib`, and `models/training_columns.joblib`):

```powershell
python churn2.py
```

3. Run the Streamlit app:

```powershell
streamlit run streamlit_app.py
```

Usage notes
- The app supports single-customer prediction via the UI and batch predictions by uploading a CSV with the original column names.
- If model artifacts are missing, the app shows a button to trigger training by running `churn2.py`.

If you want, I can run the training now and then start Streamlit for a quick local test. Would you like me to run the training script first?  