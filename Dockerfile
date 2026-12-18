FROM node:22-slim AS web-build
WORKDIR /src
COPY mazed/stage.html ./mazed/stage.html
COPY mazed/robot-fusion.png ./mazed/robot-fusion.png
COPY mazed/brain3d ./mazed/brain3d
COPY web ./web
COPY datasets/cyton-screened ./datasets/cyton-screened
COPY deploy/build_vercel.mjs ./deploy/build_vercel.mjs
RUN node deploy/build_vercel.mjs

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
COPY --from=web-build /src/public ./web
COPY deploy/start.sh ./deploy/start.sh
RUN sed -i 's/\r$//' /app/deploy/start.sh && chmod +x /app/deploy/start.sh

ENV PORT=8080 \
    BRAIN_PATH=/data/robot.npz \
    BRAIN_URL=http://127.0.0.1:8080 \
    PYTHONUNBUFFERED=1

EXPOSE 8080
CMD ["bash", "/app/deploy/start.sh"]
