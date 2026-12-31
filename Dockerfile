# Banking intent service: Flask + Gunicorn + ONNX Runtime (INT8). No PyTorch, no Transformers.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_DIR=/srv/models/onnx \
    WORKERS=2 \
    ORT_THREADS=2

WORKDIR /srv

# 1) libraries first, so Docker caches this layer when only the code changes
COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt

# 2) application code and the three model files the service needs
COPY app/ app/
COPY models/onnx/model_int8.onnx models/onnx/tokenizer.json models/onnx/labels.json models/onnx/

# run as a normal user, not root
RUN useradd --create-home appuser
USER appuser

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5000/health', timeout=3)" || exit 1

# shell form of the command so that ${WORKERS} is read from the environment
CMD ["sh", "-c", "exec gunicorn -w ${WORKERS} -b 0.0.0.0:5000 --timeout 60 app.app:app"]
