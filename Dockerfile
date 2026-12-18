FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-voice.txt requirements.txt ./
RUN pip install --no-cache-dir -r requirements-voice.txt

COPY brain ./brain
COPY eeg ./eeg
COPY mazed ./mazed
COPY web ./web
COPY deploy/start.sh ./deploy/start.sh
RUN chmod +x /app/deploy/start.sh

ENV PORT=8080 \
    BRAIN_PATH=/data/robot.npz \
    BRAIN_URL=http://127.0.0.1:8080 \
    PYTHONUNBUFFERED=1

EXPOSE 8080
CMD ["bash", "/app/deploy/start.sh"]
