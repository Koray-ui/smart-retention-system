# frontend/Dockerfile
FROM python:3.11-slim

WORKDIR /app

# Frontend sadece streamlit ve requests kullanır
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Frontend kodunu kopyala
COPY src/ ./src/

# Streamlit portunu dışa aç
EXPOSE 8501

# Streamlit başlat
CMD ["streamlit", "run", "src/frontend.py", "--server.address=0.0.0.0"]