"""Load test for the prediction service (Section 10 of the report). Standard library only.

Docker mode (starts a fresh container for each worker count, measures, removes it):
    python scripts/load_test.py --workers 1 2 4
Test an already running server instead (no Docker):
    python scripts/load_test.py --url http://127.0.0.1:5000

For every setting it sends a warm-up, then N requests with C parallel clients, and reports mean / median /
95th / 99th percentile latency, throughput (requests per second), errors and, in Docker mode, the peak
container memory sampled once per second with `docker stats`.
Close other programs while it runs and do not touch the PC, otherwise the numbers get noisy.
"""
import argparse
import csv
import json
import random
import re
import statistics
import subprocess
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--image", default="banking77-intent:1.0")
ap.add_argument("--workers", type=int, nargs="+", default=[2])
ap.add_argument("--threads", type=int, default=2, help="ONNX Runtime threads per worker")
ap.add_argument("--requests", type=int, default=500)
ap.add_argument("--concurrency", type=int, default=4)
ap.add_argument("--port", type=int, default=8000)
ap.add_argument("--url", help="test this running server instead of starting containers")
args = ap.parse_args()

ROOT = Path(__file__).resolve().parent.parent
NAME = "b77-load"
split = ROOT / "data" / "splits" / "test.csv"
if split.exists():
    texts = [r["text"] for r in csv.DictReader(open(split, encoding="utf-8"))]
else:
    texts = ["My card has not arrived yet", "Why was my transfer declined?", "I lost my card", "How do I top up my account?"]
random.seed(0)


def sh(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


def post(base, text):
    req = urllib.request.Request(base + "/predict", data=json.dumps({"text": text}).encode(), headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            r.read()
            ok = r.status == 200
    except (urllib.error.URLError, OSError):
        ok = False
    return (time.perf_counter() - t0) * 1000, ok


def to_mib(s):
    m = re.match(r"([\d.]+)\s*([KMG]i?B)", s)
    if not m: return 0.0
    return float(m.group(1)) * {"KiB": 1 / 1024, "MiB": 1, "GiB": 1024, "KB": 1 / 1024, "MB": 1, "GB": 1024}[m.group(2)]


def run_load(base, label, container=None):
    for _ in range(30):  # warm-up, not measured
        post(base, random.choice(texts))
    sample = [random.choice(texts) for _ in range(args.requests)]
    peak, stop = [0.0], threading.Event()

    def sampler():
        while not stop.is_set():
            out = sh("docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", container).stdout.split("/")[0].strip()
            peak[0] = max(peak[0], to_mib(out))
    th = threading.Thread(target=sampler, daemon=True)
    if container: th.start()
    t0 = time.perf_counter()
    with ThreadPoolExecutor(args.concurrency) as ex:
        res = list(ex.map(lambda t: post(base, t), sample))
    total = time.perf_counter() - t0
    stop.set()
    if container: th.join(timeout=5)
    lat = sorted(l for l, ok in res if ok)
    errors = sum(1 for _, ok in res if not ok)
    out = dict(setting=label, requests=args.requests, concurrency=args.concurrency, errors=errors,
               mean_ms=round(statistics.mean(lat), 1), median_ms=round(statistics.median(lat), 1),
               p95_ms=round(lat[int(0.95 * len(lat)) - 1], 1), p99_ms=round(lat[int(0.99 * len(lat)) - 1], 1),
               throughput_rps=round(args.requests / total, 1), peak_memory_mib=round(peak[0]) if container else None)
    print(json.dumps(out))
    return out


results = []
if args.url:
    results.append(run_load(args.url.rstrip("/"), "external server"))
else:
    for w in args.workers:
        sh("docker", "rm", "-f", NAME)
        r = sh("docker", "run", "-d", "--name", NAME, "-p", f"{args.port}:5000", "-e", f"WORKERS={w}", "-e", f"ORT_THREADS={args.threads}", args.image)
        if r.returncode != 0:
            raise SystemExit("docker run failed:\n" + r.stderr)
        base = f"http://127.0.0.1:{args.port}"
        t0 = time.time()
        while time.time() - t0 < 60:
            try:
                urllib.request.urlopen(base + "/health", timeout=1); break
            except OSError:
                time.sleep(0.1)
        else:
            print(sh("docker", "logs", NAME).stdout); sh("docker", "rm", "-f", NAME)
            raise SystemExit("service did not start")
        results.append(run_load(base, f"{w} worker(s), {args.threads} ORT threads each", NAME))
        sh("docker", "rm", "-f", NAME)

out = ROOT / "results" / "load_test.json"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(results, indent=2))
print("\n===== FOR THE REPORT (copy everything below) =====")
print(json.dumps(results, indent=2))
