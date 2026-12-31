"""Measure the Docker container: image size, start-up time (docker run -> first successful /health),
and memory after start. Run from the project root while Docker Desktop is running:

    python scripts/measure_container.py
    python scripts/measure_container.py --workers 4 --port 8000

It builds nothing: build the image first with  docker build -t banking77-intent:1.0 .
"""
import argparse
import json
import subprocess
import time
import urllib.error
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--image", default="banking77-intent:1.0")
ap.add_argument("--port", type=int, default=8000)
ap.add_argument("--workers", type=int, default=2)
ap.add_argument("--threads", type=int, default=2)
args = ap.parse_args()
NAME = "b77-measure"


def sh(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


subprocess.run(["docker", "rm", "-f", NAME], capture_output=True)
size = json.loads(sh("docker", "image", "inspect", args.image).stdout)[0]["Size"] / 1e6
print(f"image size: {size:.0f} MB")

t0 = time.perf_counter()
run = sh("docker", "run", "-d", "--name", NAME, "-p", f"{args.port}:5000",
         "-e", f"WORKERS={args.workers}", "-e", f"ORT_THREADS={args.threads}", args.image)
if run.returncode != 0:
    raise SystemExit("docker run failed:\n" + run.stderr)

url = f"http://127.0.0.1:{args.port}/health"
ready = None
while time.perf_counter() - t0 < 90:
    try:
        with urllib.request.urlopen(url, timeout=1) as r:
            if r.status == 200:
                ready = time.perf_counter() - t0
                break
    except (urllib.error.URLError, ConnectionError, OSError):
        time.sleep(0.05)
if ready is None:
    print(sh("docker", "logs", NAME).stdout)
    sh("docker", "rm", "-f", NAME)
    raise SystemExit("service did not become ready within 90 s")
print(f"start-up time (docker run -> first /health 200): {ready:.2f} s  ({args.workers} workers)")

req = urllib.request.Request(f"http://127.0.0.1:{args.port}/predict", data=json.dumps({"text": "My card has not arrived yet"}).encode(),
                             headers={"Content-Type": "application/json"})
print("test prediction:", urllib.request.urlopen(req, timeout=5).read().decode().strip())

time.sleep(2)
print("memory:", sh("docker", "stats", "--no-stream", "--format", "{{.MemUsage}} ({{.MemPerc}}), CPU {{.CPUPerc}}", NAME).stdout.strip())
sh("docker", "rm", "-f", NAME)
print("container removed")
