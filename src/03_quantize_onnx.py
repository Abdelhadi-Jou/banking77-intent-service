"""Step 3: export the fine-tuned model to ONNX, quantize it to INT8, and compare size, accuracy, latency, memory.

Run from the project root (after step 2):
    python src/03_quantize_onnx.py

Serving path used for every measurement: `tokenizers` (tokenizer.json) + ONNX Runtime, no PyTorch, no Transformers.
The latency/memory benchmarks run in a fresh subprocess per model, so memory numbers are not polluted by PyTorch.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "distilbert_banking77"
ONNX_DIR = ROOT / "models" / "onnx"
RESULTS = ROOT / "results"
MAX_LEN = 64


# ====================================================================== benchmark mode (subprocess)
def bench(model_path, threads, n_runs=300):
    import numpy as np
    import onnxruntime as ort
    import pandas as pd
    import psutil
    from tokenizers import Tokenizer

    proc = psutil.Process()
    tk = Tokenizer.from_file(str(ONNX_DIR / "tokenizer.json"))
    tk.enable_truncation(max_length=MAX_LEN)
    texts = pd.read_csv(ROOT / "data" / "splits" / "test.csv")["text"].astype(str).tolist()
    rng = np.random.default_rng(0)
    texts = [texts[i] for i in rng.choice(len(texts), n_runs + 30, replace=False)]

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(model_path), so, providers=["CPUExecutionProvider"])

    def one(text):
        enc = tk.encode(text)
        ids = np.array([enc.ids], dtype=np.int64)
        mask = np.array([enc.attention_mask], dtype=np.int64)
        logits = sess.run(None, {"input_ids": ids, "attention_mask": mask})[0]
        return int(logits.argmax(-1)[0])

    for t in texts[:30]:  # warm-up
        one(t)
    lat = []
    for t in texts[30:]:
        t0 = time.perf_counter()
        one(t)
        lat.append((time.perf_counter() - t0) * 1000)
    mi = proc.memory_info()
    peak = getattr(mi, "peak_wset", mi.rss) / 1e6
    lat = np.array(lat)
    print(json.dumps(dict(threads=threads, runs=len(lat), mean_ms=round(float(lat.mean()), 2),
                          median_ms=round(float(np.median(lat)), 2), p95_ms=round(float(np.percentile(lat, 95)), 2),
                          rss_mb=round(mi.rss / 1e6), peak_ram_mb=round(peak))))


if len(sys.argv) > 1 and sys.argv[1] == "--bench":
    bench(sys.argv[2], int(sys.argv[3]))
    sys.exit(0)

# ====================================================================== main mode
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ONNX_DIR.mkdir(parents=True, exist_ok=True)
FP32, INT8 = ONNX_DIR / "model_fp32.onnx", ONNX_DIR / "model_int8.onnx"


def size_mb(path):
    path = Path(path)
    files = [path] + list(path.parent.glob(path.name + ".data")) + list(path.parent.glob(path.stem + ".onnx.data"))
    return round(sum(f.stat().st_size for f in set(files) if f.exists()) / 1e6, 1)


# ---- 1. export to ONNX (fp32)
tok = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).eval().to("cpu")
dummy = tok(["my card has not arrived yet", "why do you need to verify my identity"], return_tensors="pt", padding=True)
args = (dummy["input_ids"], dummy["attention_mask"])
dyn = {"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"}, "logits": {0: "batch"}}
t0 = time.perf_counter()
try:
    torch.onnx.export(model, args, str(FP32), input_names=["input_ids", "attention_mask"], output_names=["logits"],
                      dynamic_axes=dyn, opset_version=17, dynamo=False)
    how = "torch.onnx.export (TorchScript exporter)"
except Exception as e:  # newer PyTorch versions may have removed the old exporter
    print("old exporter not available, using the dynamo exporter:", type(e).__name__)
    ep = torch.onnx.export(model, args, input_names=["input_ids", "attention_mask"], output_names=["logits"],
                           dynamic_shapes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"}}, dynamo=True)
    ep.save(str(FP32))
    how = "torch.onnx.export (dynamo exporter)"
export_time = time.perf_counter() - t0
print(f"exported fp32 ONNX with {how} in {export_time:.1f}s -> {size_mb(FP32)} MB")

# ---- 2. dynamic INT8 quantization
from onnxruntime.quantization import QuantType, quantize_dynamic
t0 = time.perf_counter()
quantize_dynamic(str(FP32), str(INT8), weight_type=QuantType.QInt8)
quant_time = time.perf_counter() - t0
print(f"quantized to INT8 in {quant_time:.1f}s -> {size_mb(INT8)} MB")

# ---- 3. files needed for serving (tokenizer.json + label list)
(ONNX_DIR / "tokenizer.json").write_bytes((MODEL_DIR / "tokenizer.json").read_bytes())
(ONNX_DIR / "labels.json").write_bytes((ROOT / "data" / "labels.json").read_bytes())

# ---- 4. accuracy on the test set, using the serving path (tokenizers + onnxruntime)
import onnxruntime as ort
from tokenizers import Tokenizer

labels = json.loads((ROOT / "data" / "labels.json").read_text())
test = pd.read_csv(ROOT / "data" / "splits" / "test.csv")
texts, y = test["text"].astype(str).tolist(), test["label"].to_numpy()

tk = Tokenizer.from_file(str(ONNX_DIR / "tokenizer.json"))
tk.enable_truncation(max_length=MAX_LEN)
pad_id = tok.pad_token_id
mismatch = 0
for t in texts:  # the serving tokenizer must produce the same ids as the training tokenizer
    if tk.encode(t).ids != tok(t, truncation=True, max_length=MAX_LEN)["input_ids"]:
        mismatch += 1
print(f"tokenizer check: {len(texts) - mismatch}/{len(texts)} messages tokenized identically")


def evaluate(path):
    so = ort.SessionOptions(); so.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    preds = []
    for s in range(0, len(texts), 64):
        encs = [tk.encode(t) for t in texts[s:s + 64]]
        L = max(len(e.ids) for e in encs)
        ids = np.full((len(encs), L), pad_id, dtype=np.int64); mask = np.zeros((len(encs), L), dtype=np.int64)
        for i, e in enumerate(encs):
            ids[i, :len(e.ids)] = e.ids; mask[i, :len(e.ids)] = 1
        preds.append(sess.run(None, {"input_ids": ids, "attention_mask": mask})[0].argmax(-1))
    p = np.concatenate(preds)
    return p, accuracy_score(y, p), f1_score(y, p, average="macro", zero_division=0)


p32, acc32, f132 = evaluate(FP32)
p8, acc8, f18 = evaluate(INT8)
agree = float((p32 == p8).mean())
print(f"ONNX fp32: acc {acc32:.4f} macro-F1 {f132:.4f} | ONNX INT8: acc {acc8:.4f} macro-F1 {f18:.4f} | same prediction on {agree:.2%} of messages")

# ---- 5. CPU latency and memory, one fresh process per model and thread setting
bench_res = {}
for name, path in (("fp32", FP32), ("int8", INT8)):
    for th in (1, 4):
        out = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--bench", str(path), str(th)],
                             capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1]
        bench_res[f"{name}_{th}thread"] = json.loads(out)
        print(name, th, "thread(s):", bench_res[f"{name}_{th}thread"])

orig = json.loads((RESULTS / "distilbert_metrics.json").read_text())
size32, size8 = size_mb(FP32), size_mb(INT8)
result = dict(
    export_method=how, export_time_s=round(export_time, 1), quantization_time_s=round(quant_time, 1),
    pytorch_fp32_test_accuracy=orig["test_accuracy"], pytorch_fp32_test_macro_f1=orig["test_macro_f1"], pytorch_model_size_mb=orig["model_size_fp32_mb"],
    onnx_fp32_size_mb=size32, onnx_int8_size_mb=size8, size_change_pct=round((size8 - size32) / size32 * 100, 1),
    onnx_fp32_test_accuracy=round(float(acc32), 4), onnx_fp32_test_macro_f1=round(float(f132), 4),
    onnx_int8_test_accuracy=round(float(acc8), 4), onnx_int8_test_macro_f1=round(float(f18), 4),
    accuracy_change_points=round((acc8 - acc32) * 100, 2), macro_f1_change_points=round((f18 - f132) * 100, 2),
    int8_same_prediction_as_fp32_pct=round(agree * 100, 2),
    tokenizer_mismatches=mismatch, tokenizer_checked=len(texts),
    benchmark=bench_res,
    latency_change_4threads_pct=round((bench_res["int8_4thread"]["mean_ms"] - bench_res["fp32_4thread"]["mean_ms"]) / bench_res["fp32_4thread"]["mean_ms"] * 100, 1),
)
(RESULTS / "quantization_metrics.json").write_text(json.dumps(result, indent=2))
print("\n===== FOR THE REPORT (copy everything below) =====")
print(json.dumps(result, indent=2))
