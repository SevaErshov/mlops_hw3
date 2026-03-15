FROM python:3.12-slim

RUN apt-get update && apt-get install -y git build-essential cmake curl

WORKDIR /app

COPY requirements.txt .
COPY export_onnx.py .

RUN pip install  -r requirements.txt
RUN python3 export_onnx.py
