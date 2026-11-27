# The prediction app: web page and API for text, voice and product photos.
#
#   docker build -t tinytech-assistant .
#   docker run --rm --gpus all -p 127.0.0.1:8765:8765 -v "${PWD}/data:/app/data" \
#       -v "${PWD}/models:/app/models" -v "${PWD}/.hf:/app/.hf" tinytech-assistant
#
# Data and models are not baked into the image: scripts/setup.py creates them and they are mounted.
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

# The same pinned versions as on the computer the models were trained on (torch with CUDA 12.6).
COPY requirements.lock .
RUN pip install --no-cache-dir uv==0.13.10
# The CUDA libraries are several GB: wait longer for slow downloads, and keep what already arrived
# in a build cache, so a second attempt continues where the first one stopped.
RUN --mount=type=cache,target=/root/.cache/uv \
    UV_HTTP_TIMEOUT=900 UV_CONCURRENT_DOWNLOADS=4 UV_LINK_MODE=copy \
    uv pip install --system -r requirements.lock \
    --extra-index-url https://download.pytorch.org/whl/cu126 --index-strategy unsafe-best-match
# the speech engine (CTranslate2) looks for the CUDA libraries that came with torch
ENV LD_LIBRARY_PATH=/usr/local/lib/python3.11/site-packages/nvidia/cublas/lib:/usr/local/lib/python3.11/site-packages/nvidia/cudnn/lib

COPY src src
COPY app app
COPY configs configs
COPY scripts scripts

EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/healthz')"
CMD ["python", "app/run.py", "--host", "0.0.0.0"]
