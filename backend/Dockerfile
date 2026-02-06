# backend/Dockerfile
FROM python:3.11-slim

# Çalışma dizinini ayarla
WORKDIR /app

# Gerekli sistem kütüphanelerini yükle (XGBoost ve diğerleri için)
RUN apt-get update && apt-get install -y \
    build-essential \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Bağımlılıkları kopyala ve yükle
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Kaynak kodları ve modelleri kopyala
COPY src/ ./src/
COPY models/ ./models/

# API Portunu dışa aç
EXPOSE 8000

# Uygulamayı başlat
CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]