FROM python:3.12-slim

# XGBoost needs the OpenMP runtime, which the slim image does not include
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# run as a normal user, not root
RUN useradd --create-home appuser
USER appuser

# Render sets PORT; 10000 is its default
ENV PORT=10000
EXPOSE 10000

# One worker keeps memory low on the free tier; threads handle concurrent requests
CMD gunicorn --bind 0.0.0.0:${PORT} --workers 1 --threads 4 --timeout 120 app:app
