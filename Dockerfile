FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY coach ./coach

ENV COACH_DATA_DIR=/app/data
VOLUME ["/app/data"]
EXPOSE 8000

CMD ["python", "-m", "coach", "serve", "--host", "0.0.0.0", "--port", "8000"]
