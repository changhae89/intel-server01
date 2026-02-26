from pydantic import BaseModel

class SalesInput(BaseModel):
    tv: float
    radio: float
    newspaper: float

class SalesOutput(BaseModel):
    predicted_sales: float