# Packages the API + Streamlit app + model code. The live USB (Record3D) script is NOT containerised:
# USB devices do not pass through to Docker on Windows.
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY blindnav ./blindnav
COPY api ./api
COPY app ./app

# Mount trained weights at /models (see docker-compose.yml). Falls back to pretrained yolov8n.pt.
ENV BLINDNAV_MODEL=yolov8n.pt \
    API_URL=http://localhost:8000
EXPOSE 8000 8501

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
