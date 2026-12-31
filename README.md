# Banking intent service (BANKING77, DistilBERT, ONNX INT8, Flask, Docker)

Course project, Computing Systems for Data Science and AI (03007305), Al-Ahliyya Amman University.
Author: Abdelhadi Abdallah Joudeh (202411881), individual project.

A user sends a short banking message such as "My card has not arrived yet" and the service returns the
customer's intent out of 77 classes (here: `card_arrival`).

- Code: https://github.com/Abdelhadi-Jou/banking77-intent-service
- Model, ONNX files and model card: https://huggingface.co/Abdelhadi04/banking77-distilbert
- Data: BANKING77 (PolyAI, CC BY 4.0), downloaded automatically by `src/01_data_baseline.py`

## Results (test set, 3,080 messages)

| Model | Accuracy | Macro-F1 | Size | CPU latency per message (4 threads) |
|---|---|---|---|---|
| TF-IDF + logistic regression (baseline) | 89.06% | 0.8907 | n/a | n/a |
| DistilBERT fine-tuned (FP32, ONNX) | 91.36% | 0.9134 | 268.2 MB | 6.5 ms |
| DistilBERT, ONNX INT8 (served) | 90.88% | 0.9088 | 67.4 MB | 2.6 ms |

The Docker image is 580 MB. Two Gunicorn workers handled 270 requests per second on my PC (see the report).

## Folder structure

```
src/                 01_data_baseline.py, 02_train_distilbert.py, 03_quantize_onnx.py, 04_upload_hf.py
app/                 Flask application (app.py)
tests/               pytest tests for the API (test_api.py)
scripts/             measure_container.py (image size, start-up, memory), load_test.py (latency, throughput)
docs/                model_card.md (the Hugging Face model card)
Dockerfile, .dockerignore, requirements-serve.txt   container build
requirements-train.txt, requirements.txt            training environment
models/              created by the scripts (not in Git): distilbert_banking77/ and onnx/
results/             metrics (JSON/CSV) and figures written by the scripts
data/                BANKING77 files and the split (not in Git, downloaded by step 1)
```

The folders `models/` and `data/` are listed in `.gitignore` because the files are large. The submitted zip
contains them. If a folder is missing, create it by running the steps below or download the models from
the Hugging Face repository (`onnx/model_int8.onnx`, `onnx/labels.json`, `tokenizer.json`) into
`models/onnx/`.

## 1. Set up the environment

Tested on Windows 11, Python 3.11.9, an NVIDIA RTX 4060 Ti (8 GB) and Docker Desktop.

```
py -3.11 -m venv .venv
.venv\Scripts\activate
```

Install PyTorch with CUDA first, using the command from https://pytorch.org/get-started/locally
(choose Stable, Windows, Pip, Python and the newest CUDA). Then:

```
pip install -r requirements-train.txt
```

Training also works on a CPU, only slower. `requirements.txt` is the full `pip freeze` of the environment
that produced the report; `requirements-serve.txt` lists only the libraries inside the container.

## 2. Train and evaluate (run from the project root, in this order)

```
python src/01_data_baseline.py        # download, leakage check, 90/10 split, TF-IDF baseline  (about 1 minute)
python src/02_train_distilbert.py     # fine-tune DistilBERT, measure time/VRAM/RAM, evaluate   (about 2 minutes on a GPU)
python src/03_quantize_onnx.py        # ONNX export, INT8 quantization, size/accuracy/latency/memory comparison
```

Each script prints a block called FOR THE REPORT and writes JSON, CSV and figures to `results/`.
The random seed is 42, so the split is reproducible. Training options: `--epochs 4 --batch-size 32 --lr 5e-5 --max-len 64`.
The test set is used once, after the model is chosen on the validation set.

Optional, publish to Hugging Face (needs a write token, typed hidden or set in `HF_TOKEN`; never commit it):

```
python src/04_upload_hf.py
```

## 3. Run the API locally

```
pip install -r requirements-serve.txt pytest
python app/app.py
```

Then, from a second terminal:

```
curl -X POST http://127.0.0.1:5000/predict -H "Content-Type: application/json" -d "{\"text\": \"My card has not arrived yet\"}"
curl http://127.0.0.1:5000/health
```

Endpoints: `POST /predict` with `{"text": "..."}` returns `{"intent": "...", "confidence": ...}`;
`GET /health` returns the status and the number of labels. Bad input returns JSON errors with status
400 (missing, empty or wrong-type text), 405 (wrong method), 413 (text over 500 characters or body over 16 KB).
Gunicorn does not run on Windows, so the local run uses Flask's own server; the container uses Gunicorn.

## 4. Run the automated tests

```
pytest -v
```

23 tests: valid input, missing field, empty and whitespace text, wrong types, too long, wrong method,
broken JSON, unknown route, and 300 real test messages that must reach at least 85% accuracy.
Expected: `23 passed`.

## 5. Build and run the Docker container

Needs `models/onnx/model_int8.onnx`, `tokenizer.json` and `labels.json` (created by step 3).

```
docker build -t banking77-intent:1.0 .
docker run -d --name b77 -p 8000:5000 banking77-intent:1.0
```

Wait about 30 seconds until `docker ps` shows `(healthy)`, then:

```
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"text\": \"My card has not arrived yet\"}"
docker stop b77
docker rm b77
```

Gunicorn runs 2 workers by default. Change it with `-e WORKERS=4` and `-e ORT_THREADS=2`.

## 6. Measurements used in the report

```
python scripts/measure_container.py              # image size, start-up time, test prediction, idle memory
python scripts/load_test.py --workers 1 2 4      # 500 requests, 4 clients, per worker count; starts its own containers
```

Hardware and training measurements come from `src/02_train_distilbert.py` (time, `torch.cuda.max_memory_allocated`,
`psutil`) and `src/03_quantize_onnx.py` (size, latency over 300 runs with 1 and 4 threads, per-process memory).
Close other programs and do not touch the PC while the measurements run.

## Cloud deployment

The service was not deployed to a cloud platform (local-only deployment approved by the instructor). The cloud
cost in the report is an estimate from Google Cloud Run's published prices. The same Docker image can be pushed
to any container platform.

## Limits

English only, one banking domain and 77 fixed intents (no "unknown" class). It is a coursework model and is not
meant for real financial decisions. See Section 11 of the report.

## Licenses and credits

Code: for coursework use. Dataset BANKING77: CC BY 4.0 (Casanueva et al., 2020, arXiv:2003.04807).
Base model `distilbert/distilbert-base-uncased`: Apache 2.0 (Sanh et al., 2019, arXiv:1910.01108).
