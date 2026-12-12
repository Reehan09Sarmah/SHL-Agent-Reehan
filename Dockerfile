FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

# shell form so ${PORT} expands; the platform injects PORT
CMD uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}
