from fastapi import FastAPI
from pathlib import Path
import joblib
import pandas as pd

from schemas import SalesInput, SalesOutput

app = FastAPI()

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "ad.pkl"

loaded = joblib.load(MODEL_PATH)
ad_model = loaded["model"] if isinstance(loaded, dict) else loaded

print("model loaded:", MODEL_PATH)

@app.post("/sales_predict", response_model=SalesOutput)
def sales_predict(data: SalesInput):
    X = pd.DataFrame([[data.tv, data.radio, data.newspaper]],
                     columns=["TV", "Radio", "Newspaper"])
    pred = float(ad_model.predict(X)[0])
    return SalesOutput(predicted_sales=round(pred, 2))