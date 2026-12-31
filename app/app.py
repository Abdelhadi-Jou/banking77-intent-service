"""Banking intent API: Flask + ONNX Runtime (INT8) + tokenizers. No PyTorch, no Transformers.

Endpoints
  POST /predict   {"text": "..."}  ->  {"intent": "...", "confidence": 0.97}
  GET  /health    ->  {"status": "ok", ...}

Local run (Windows/Linux):   python app/app.py
Production (Docker, Linux):  gunicorn -w 2 -b 0.0.0.0:5000 app.app:app
Settings through environment variables: MODEL_DIR, ORT_THREADS, MAX_CHARS.
"""
import logging
import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from flask import Flask, jsonify, request
from tokenizers import Tokenizer
from werkzeug.exceptions import HTTPException

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = Path(os.environ.get("MODEL_DIR", ROOT / "models" / "onnx"))
ORT_THREADS = int(os.environ.get("ORT_THREADS", "2"))
MAX_CHARS = int(os.environ.get("MAX_CHARS", "500"))
MAX_TOKENS = 64

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("banking-intent-api")

# ---- load once per process (each Gunicorn worker loads its own copy)
_t0 = time.perf_counter()
tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
tokenizer.enable_truncation(max_length=MAX_TOKENS)
import json
LABELS = json.loads((MODEL_DIR / "labels.json").read_text())
_opts = ort.SessionOptions()
_opts.intra_op_num_threads = ORT_THREADS
_opts.inter_op_num_threads = 1
session = ort.InferenceSession(str(MODEL_DIR / "model_int8.onnx"), _opts, providers=["CPUExecutionProvider"])
log.info("model loaded in %.2fs (%d labels, %d ORT threads)", time.perf_counter() - _t0, len(LABELS), ORT_THREADS)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024  # reject request bodies larger than 16 KB


def error(code, message):
    return jsonify({"error": message}), code


@app.errorhandler(HTTPException)
def handle_http_error(e):
    # 404, 405, 413 ... as JSON instead of HTML
    return error(e.code, e.description)


@app.errorhandler(Exception)
def handle_unexpected(e):
    log.exception("unexpected error")  # details stay in the server log only
    return error(500, "internal server error")


def predict_intent(text):
    enc = tokenizer.encode(text)
    ids = np.array([enc.ids], dtype=np.int64)
    mask = np.array([enc.attention_mask], dtype=np.int64)
    logits = session.run(None, {"input_ids": ids, "attention_mask": mask})[0][0]
    z = logits - logits.max()
    probs = np.exp(z) / np.exp(z).sum()
    k = int(probs.argmax())
    return LABELS[k], float(probs[k])


@app.get("/health")
def health():
    return jsonify({"status": "ok", "model": "distilbert-banking77-int8", "labels": len(LABELS)})


@app.post("/predict")
def predict():
    data = request.get_json(silent=True)
    if data is None:
        return error(400, "request body must be valid JSON (Content-Type: application/json)")
    if not isinstance(data, dict):
        return error(400, "JSON body must be an object like {\"text\": \"...\"}")
    if "text" not in data:
        return error(400, "missing field 'text'")
    text = data["text"]
    if not isinstance(text, str):
        return error(400, "'text' must be a string")
    if not text.strip():
        return error(400, "'text' must not be empty")
    if len(text) > MAX_CHARS:
        return error(413, f"'text' is longer than {MAX_CHARS} characters")
    intent, confidence = predict_intent(text.strip())
    return jsonify({"intent": intent, "confidence": round(confidence, 4)})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
