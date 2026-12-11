from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
import joblib

# Entrada del API: los valores de los días d1 a d5.
class ApiInput(BaseModel):
    features: List[float]

# Salida del API: el pronóstico del día d6.
class ApiOutput(BaseModel):
    forecast: float

app = FastAPI()
model = joblib.load("model.joblib")

# Endpoint que recibe las características y retorna el pronóstico del modelo.
@app.post("/predict")
async def predict(data: ApiInput) -> ApiOutput:
    forecast = model.predict([data.features])[0]
    return ApiOutput(forecast=float(forecast))
