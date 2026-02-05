# fast api
from fastapi import FastAPI
import joblib
import pandas as pd

app = FastAPI()

model = joblib.load("models/final_sales_model.joblib")

@app.get("/")
def home():
    return {"message": "API is running"}

@app.post("/predict")
def predict(TV: float, radio: float, newspaper: float):
    data = pd.DataFrame([[TV, radio, newspaper]], 
                        columns=['TV','radio','newspaper'])
    pred = model.predict(data)[0]
    return {"Predicted Sales": float(pred)}
