import os
from fastapi import FastAPI, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm
import joblib
import pandas as pd
import numpy as np
from contextlib import asynccontextmanager
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate

from .schemas import Token, CustomerInput, CampaignInput, ChurnPredictionOutput, CampaignOutput
from .auth import create_access_token, get_current_user, verify_password, get_password_hash

# Global değişkenler
ml_models = {}
llm_engine = None

# Sahte Kullanıcı Veritabanı
fake_users_db = {
    "admin": {
        "username": "admin",
        "hashed_password": get_password_hash("admin123") # Şifre: admin123
    }
}

@asynccontextmanager
async def lifespan(app: FastAPI):
    # 1. ML Modellerini Yükle
    try:
        print("📥 ML Modelleri yükleniyor...")
        ml_models["xgb"] = joblib.load("models/xgb_churn_model.joblib")
        ml_models["encoders"] = joblib.load("models/label_encoders.joblib")
        print("✅ ML Modelleri hazır.")
    except Exception as e:
        print(f"❌ ML Model yükleme hatası: {e}")

    # 2. LLM Motorunu Başlat (Ollama)
    global llm_engine
    try:
        # Ortam değişkeninden IP'yi al (Yoksa localhost kullan)
        ollama_url = os.getenv("OLLAMA_HOST", "http://localhost:11434")
        
        # Loga bas (Hata ayıklamak için)
        print(f"DEBUG: Connecting to Ollama at {ollama_url}")
        
        # base_url parametresi İLE başlat
        llm_engine = OllamaLLM(model="llama3", base_url=ollama_url)
        
        print("✅ Ollama hazır ve bağlandı.")
    except Exception as e:
        print(f"❌ Ollama hatası: {e}")

    yield
    ml_models.clear()

app = FastAPI(title="Smart Retention System API", lifespan=lifespan)

# --- LOGIN ENDPOINT ---
@app.post("/token", response_model=Token)
async def login_for_access_token(form_data: OAuth2PasswordRequestForm = Depends()):
    user = fake_users_db.get(form_data.username)
    if not user or not verify_password(form_data.password, user["hashed_password"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    access_token = create_access_token(data={"sub": user["username"]})
    return {"access_token": access_token, "token_type": "bearer"}

# --- ML PREDICTION ENDPOINT ---
@app.post("/predict_churn", response_model=ChurnPredictionOutput)
def predict_churn(input_data: CustomerInput, current_user: dict = Depends(get_current_user)):
    if "xgb" not in ml_models:
        raise HTTPException(status_code=503, detail="ML Model not loaded")

    try:
        # Gelen veriyi DataFrame'e çevir
        # Pydantic v2 uyumluluğu için model_dump, yoksa dict
        if hasattr(input_data, "model_dump"):
             data = input_data.model_dump()
        else:
             data = input_data.dict()
             
        df = pd.DataFrame([data])

        # Preprocessing (Label Encoding)
        encoders = ml_models["encoders"]
        for col, le in encoders.items():
            if col in df.columns:
                # Bilinmeyen kategori gelirse hata vermemesi için güvenli dönüşüm
                df[col] = df[col].apply(lambda x: le.transform([x])[0] if x in le.classes_ else -1)

        # Tahmin
        model = ml_models["xgb"]
        prob = model.predict_proba(df)[0][1] # Churn olasılığı
        prediction = "Yes" if prob > 0.5 else "No"
        
        # Feature Importance (Neden gidiyor?)
        risk_factor = "High Monthly Charges" if input_data.MonthlyCharges > 90 else "Contract Type"
        
        # Loglama
        print(f"DEBUG: Prediction: {prediction}, Prob: {prob}")

        return {
            "customer_id": "Unknown",
            "churn_prediction": prediction,
            "churn_probability": float(prob),
            "risk_factor": risk_factor
        }
    except Exception as e:
        print(f"ERROR inside predict_churn: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# --- LLM CAMPAIGN ENDPOINT ---
@app.post("/generate_campaign", response_model=CampaignOutput)
def generate_campaign(input_data: CampaignInput, current_user: dict = Depends(get_current_user)):
    if not llm_engine:
        raise HTTPException(status_code=503, detail="LLM Service not available")

    # Prompt Şablonu
    template = """
    You are a Customer Success Manager.
    Customer Details: {customer_info}
    Risk Factor: {churn_reason}
    Task: Write a short, personalized retention email offering a discount.
    """
    
    prompt = PromptTemplate(input_variables=["customer_info", "churn_reason"], template=template)
    chain = prompt | llm_engine
    
    email_content = chain.invoke({
        "customer_info": str(input_data.customer_info),
        "churn_reason": input_data.churn_reason
    })

    return {"email_content": email_content}