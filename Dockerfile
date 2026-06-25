FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY serve_api.py .
COPY classifier.onnx .
COPY classifier.onnx.data .
COPY segmentor.onnx .
COPY segmentor.onnx.data .
COPY deploy_config.json .

ENV PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "uvicorn serve_api:app --host 0.0.0.0 --port ${PORT}"]