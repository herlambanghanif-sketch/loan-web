import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

app = FastAPI(title="Loan Approval Prediction API")

# Load model sekali saat server menyala
model = joblib.load("models/loan_model.joblib")

class LoanInput(BaseModel):
    gender: str
    married: str
    dependents: int
    applicant_income: float
    loan_amount: float
    credit_history: int

@app.get("/")
def read_index():
    return FileResponse("static/index.html")

@app.post("/predict")
def predict_loan(data: LoanInput):
    input_df = pd.DataFrame([data.model_dump()])
    prediction = int(model.predict(input_df)[0])
    probabilities = model.predict_proba(input_df)[0]

    status = "DISETUJUI" if prediction == 1 else "DITOLAK"
    confidence = round(float(probabilities[prediction]) * 100, 1)

    return {
        "prediction": prediction,
        "status": status,
        "confidence": confidence,
    }