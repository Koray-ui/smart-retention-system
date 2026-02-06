import os
import pandas as pd
from kaggle.api.kaggle_api_extended import KaggleApi

DATASET_NAME = "blastchar/telco-customer-churn"
DATA_PATH = "data"
CSV_FILE = f"{DATA_PATH}/Telco-Customer-Churn.csv"

def load_data():
    """
    Kaggle API kullanarak Telco Customer Churn verisetini indirir.
    """
    if not os.path.exists(DATA_PATH):
        os.makedirs(DATA_PATH)

    # Dosya zaten varsa indirme
    if os.path.exists(CSV_FILE):
        print(f"✅ Veri seti zaten mevcut: {CSV_FILE}")
        return pd.read_csv(CSV_FILE)

    print(f"⬇️ Kaggle üzerinden veri indiriliyor: {DATASET_NAME}...")
    
    try:
        api = KaggleApi()
        api.authenticate()
        api.dataset_download_files(DATASET_NAME, path=DATA_PATH, unzip=True)
        print("✅ İndirme ve çıkartma başarılı.")
        return pd.read_csv(CSV_FILE)
    
    except Exception as e:
        print(f"❌ Hata: Kaggle API hatası. 'kaggle.json' dosyanızın kurulu olduğundan emin olun.\nHata Detayı: {e}")
        raise e

if __name__ == "__main__":
    df = load_data()
    print(f"Veri Boyutu: {df.shape}")
    print(df.head())