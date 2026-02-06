import pandas as pd
import numpy as np
import joblib
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
from data_loader import load_data  # Yeni veri yükleyiciyi kullanıyoruz

# Kayıt Yolları
MODEL_PATH = "models/xgb_churn_model.joblib"
ENCODER_PATH = "models/label_encoders.joblib"

def train():
    # 1. Veriyi Yükle
    df = load_data()
    
    # 2. Veri Temizliği (Gerçek Veri Setine Özel)
    print("🧹 Veri temizleniyor...")
    
    # 'TotalCharges' object olarak gelir, sayıya çevirirken hataları (boşlukları) NaN yap
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    
    # NaN olan satırları at (Çok az sayıda var, ~11 satır)
    df.dropna(inplace=True)
    
    # 'SeniorCitizen' kolonunu kategorik algılaması için string'e çevirebiliriz (Opsiyonel ama iyi pratik)
    df['SeniorCitizen'] = df['SeniorCitizen'].astype(str)
    
    # customerID model için gereksiz
    if 'customerID' in df.columns:
        df = df.drop(columns=['customerID'])
    
    # 3. Label Encoding
    le_dict = {}
    categorical_cols = df.select_dtypes(include=['object']).columns
    
    print(f"🔠 Kategorik kolonlar dönüştürülüyor: {list(categorical_cols)}")
    
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        le_dict[col] = le
    
    # 4. Feature - Target Ayrımı
    X = df.drop(columns=['Churn'])
    y = df['Churn']
    
    # 5. Eğitim - Test Ayrımı
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print("🚀 Model eğitimi başlıyor (GPU Kullanılıyor)...")
    
    # GPU KULLANIMI
    # Not: Eğer GPU yoksa 'device="cuda"' satırını silin.
    model = XGBClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=4,
        device="cuda",      # GPU aktif
        tree_method="hist", # GPU için optimize metod
        eval_metric="logloss",
        early_stopping_rounds=10
    )
    
    model.fit(
        X_train, y_train, 
        eval_set=[(X_test, y_test)], 
        verbose=False
    )
    
    # 6. Değerlendirme
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    
    print("\n📊 Model Başarısı:")
    print(f"Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred))
    
    # 7. Kaydetme
    joblib.dump(model, MODEL_PATH)
    joblib.dump(le_dict, ENCODER_PATH)
    print(f"✅ Model ve Encoderlar kaydedildi: {MODEL_PATH}")

if __name__ == "__main__":
    train()