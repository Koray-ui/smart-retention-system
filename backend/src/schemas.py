from pydantic import BaseModel
from typing import Optional

# 1. Token Modelleri (Login için)
class Token(BaseModel):
    access_token: str
    token_type: str

class TokenData(BaseModel):
    username: Optional[str] = None

# 2. ML Tahmin Modeli (Girdi)
class CustomerInput(BaseModel):
    # Modelin beklediği özellikler (Eğitimdeki sırayla uyumlu olmalı)
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float 

# 3. LLM Kampanya Modeli (Girdi)
class CampaignInput(BaseModel):
    customer_info: dict  # Müşteri verileri (JSON)
    churn_reason: str    # ML modelinden gelen risk sebebi

# 4. API Çıktı Modelleri
class ChurnPredictionOutput(BaseModel):
    customer_id: str
    churn_prediction: str  # "Yes" / "No"
    churn_probability: float
    risk_factor: str       # Modelin bulduğu en önemli sebep

class CampaignOutput(BaseModel):
    email_content: str