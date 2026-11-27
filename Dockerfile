# VisionLab: AI-assisted image annotation
#
# Start everything with one command:
#     docker compose up --build
# then open http://localhost:8501

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# OpenCV, installed by Ultralytics, needs libGL and GLib. Debian 13
# (current python:*-slim) names the GLib package libglib2.0-0t64,
# Debian 12 libglib2.0-0; try both.
RUN apt-get update \
    && (apt-get install -y --no-install-recommends libgl1 libglib2.0-0t64 \
        || apt-get install -y --no-install-recommends libgl1 libglib2.0-0) \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# PyTorch first, so Ultralytics does not pull the large CUDA build.
# CPU by default; docker-compose.gpu.yml switches to the CUDA 12.8 build.
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
RUN pip install --index-url ${TORCH_INDEX_URL} torch==2.9.0 torchvision==0.24.0

COPY requirements.txt .
RUN pip install -r requirements.txt

# Pretrained YOLO11n weights (COCO), verified against the file used in
# reports/evaluation so the container runs exactly the evaluated model.
ARG MODEL_URL=https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt
ARG MODEL_SHA256=0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1
RUN mkdir -p models \
    && python -c "import urllib.request; urllib.request.urlretrieve('${MODEL_URL}', 'models/yolo11n.pt')" \
    && echo "${MODEL_SHA256}  models/yolo11n.pt" | sha256sum -c -

COPY . .

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=4)"

CMD ["streamlit", "run", "app.py", \
     "--server.address=0.0.0.0", "--server.port=8501", \
     "--server.headless=true", "--browser.gatherUsageStats=false"]
