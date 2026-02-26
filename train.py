from pathlib import Path
import pandas as pd
import joblib
import sklearn
from sklearn.ensemble import RandomForestRegressor

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "advertising.csv"
MODEL_PATH = BASE_DIR / "ad.pkl"

df = pd.read_csv(CSV_PATH)

# 컬럼명 케이스 대응
cols = {c.lower(): c for c in df.columns}
def col(name: str) -> str:
    if name.lower() not in cols:
        raise ValueError(f"CSV에 '{name}' 컬럼이 없음. 현재 컬럼: {list(df.columns)}")
    return cols[name.lower()]

X = df[[col("TV"), col("Radio"), col("Newspaper")]]
y = df[col("Sales")]

model = RandomForestRegressor(random_state=42)
model.fit(X, y)

payload = {"model": model, "sklearn_version": sklearn.__version__}
joblib.dump(payload, MODEL_PATH)

print("saved:", MODEL_PATH)
print("sklearn:", sklearn.__version__)