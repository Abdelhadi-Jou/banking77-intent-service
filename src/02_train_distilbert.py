"""Step 2: fine-tune DistilBERT on BANKING77, measure resources, evaluate once on the test set.

Run from the project root (after step 1):
    python src/02_train_distilbert.py
Optional: python src/02_train_distilbert.py --epochs 5 --batch-size 32 --lr 5e-5

Outputs (results/ and models/):
    models/distilbert_banking77/      model + tokenizer (tokenizer.json is used later for serving)
    results/distilbert_metrics.json   every number needed for Sections 4 and 5 of the report
    results/training_log.csv, training_curve.png, confusion_matrix.png, worst_classes.png,
    results/top_confusions.csv, results/distilbert_report.txt
"""
import argparse
import copy
import json
import os
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import torch
import transformers
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

MODEL_NAME = os.environ.get("MODEL_NAME", "distilbert/distilbert-base-uncased")
ROOT = Path(__file__).resolve().parent.parent
SPLITS, RESULTS, MODELS = ROOT / "data" / "splits", ROOT / "results", ROOT / "models"
OUT_DIR = MODELS / "distilbert_banking77"
RESULTS.mkdir(exist_ok=True, parents=True)
MODELS.mkdir(exist_ok=True, parents=True)

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=4)
ap.add_argument("--batch-size", type=int, default=32)
ap.add_argument("--lr", type=float, default=5e-5)
ap.add_argument("--max-len", type=int, default=64)
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()

random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
device = "cuda" if torch.cuda.is_available() else "cpu"
use_amp = device == "cuda"
print(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if use_amp else "  (WARNING: no GPU, training will be slow)"))
proc = psutil.Process()


def sync():
    if use_amp:
        torch.cuda.synchronize()


# ------------------------------------------------------------------ data
train_df = pd.read_csv(SPLITS / "train.csv")
val_df = pd.read_csv(SPLITS / "val.csv")
test_df = pd.read_csv(SPLITS / "test.csv")
labels = json.loads((ROOT / "data" / "labels.json").read_text())
num_labels = len(labels)

t_load = time.perf_counter()
tok = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME, num_labels=num_labels, ignore_mismatched_sizes=True,
    id2label={i: l for i, l in enumerate(labels)}, label2id={l: i for i, l in enumerate(labels)})
model.to(device)
load_time = time.perf_counter() - t_load
n_params = sum(p.numel() for p in model.parameters())
print(f"parameters: {n_params:,}  (model load {load_time:.1f}s)")


def encode(df):
    enc = tok(df["text"].tolist(), truncation=True, max_length=args.max_len)
    return [{"input_ids": enc["input_ids"][i], "attention_mask": enc["attention_mask"][i]} for i in range(len(df))], df["label"].tolist()


def make_batches(feats, ys, bs, shuffle):
    idx = list(range(len(feats)))
    if shuffle:
        random.shuffle(idx)
    for s in range(0, len(idx), bs):
        sel = idx[s:s + bs]
        batch = tok.pad([feats[i] for i in sel], return_tensors="pt")
        batch = {k: v.to(device) for k, v in batch.items() if k in ("input_ids", "attention_mask")}
        yield batch, torch.tensor([ys[i] for i in sel], device=device)


tr_x, tr_y = encode(train_df)
va_x, va_y = encode(val_df)
te_x, te_y = encode(test_df)
lens = [len(x["input_ids"]) for x in tr_x]
print(f"tokens per message (train): mean {np.mean(lens):.1f}  max {max(lens)}  (cut at {args.max_len})")


@torch.no_grad()
def predict(feats, ys):
    model.eval()
    preds = []
    for batch, _ in make_batches(feats, ys, 128, False):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = model(**batch).logits
        preds.append(logits.argmax(-1).cpu())
    return torch.cat(preds).numpy()


# ------------------------------------------------------------------ train
steps_per_epoch = (len(tr_x) + args.batch_size - 1) // args.batch_size
total_steps = steps_per_epoch * args.epochs
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
sched = get_linear_schedule_with_warmup(opt, int(0.1 * total_steps), total_steps)
print(f"training: {args.epochs} epochs x {steps_per_epoch} steps = {total_steps} steps, batch {args.batch_size}, lr {args.lr}")

if use_amp:
    torch.cuda.reset_peak_memory_stats()
log, best_state, best_f1 = [], None, -1.0
sync(); t_train = time.perf_counter()
for epoch in range(1, args.epochs + 1):
    model.train()
    t_ep = time.perf_counter(); losses = []
    for batch, y in make_batches(tr_x, tr_y, args.batch_size, True):
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            loss = model(**batch, labels=y).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        losses.append(loss.item())
    sync(); ep_time = time.perf_counter() - t_ep
    vp = predict(va_x, va_y)
    v_acc, v_f1 = accuracy_score(va_y, vp), f1_score(va_y, vp, average="macro", zero_division=0)
    log.append(dict(epoch=epoch, train_loss=float(np.mean(losses)), val_acc=v_acc, val_macro_f1=v_f1, epoch_time_s=ep_time))
    print(f"epoch {epoch}: loss {np.mean(losses):.4f}  val acc {v_acc:.4f}  val macro-F1 {v_f1:.4f}  ({ep_time:.1f}s, {steps_per_epoch / ep_time:.1f} steps/s)")
    if v_f1 > best_f1:
        best_f1, best_epoch = v_f1, epoch
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
sync(); train_time = time.perf_counter() - t_train
peak_vram_alloc = torch.cuda.max_memory_allocated() / 1e6 if use_amp else 0.0
peak_vram_reserved = torch.cuda.max_memory_reserved() / 1e6 if use_amp else 0.0
mi = proc.memory_info()
peak_ram = getattr(mi, "peak_wset", mi.rss) / 1e6   # Windows peak working set; falls back to current RSS elsewhere
print(f"\ntraining loop: {train_time:.1f}s  ({total_steps / train_time:.1f} steps/s)  best epoch {best_epoch}")
print(f"peak VRAM allocated {peak_vram_alloc:.0f} MB, reserved {peak_vram_reserved:.0f} MB; peak RAM {peak_ram:.0f} MB")

# ------------------------------------------------------------------ final test evaluation (once)
model.load_state_dict(best_state)
pred = predict(te_x, te_y)
acc, macro_f1 = accuracy_score(te_y, pred), f1_score(te_y, pred, average="macro", zero_division=0)
print(f"TEST accuracy {acc:.4f}  macro-F1 {macro_f1:.4f}")

# ------------------------------------------------------------------ save model + tokenizer
OUT_DIR.mkdir(parents=True, exist_ok=True)
model.save_pretrained(OUT_DIR)
tok.save_pretrained(OUT_DIR)
size_mb = sum(f.stat().st_size for f in OUT_DIR.glob("*.safetensors")) / 1e6

# ------------------------------------------------------------------ figures and tables
pd.DataFrame(log).to_csv(RESULTS / "training_log.csv", index=False)
(RESULTS / "distilbert_report.txt").write_text(classification_report(te_y, pred, target_names=labels, digits=3, zero_division=0))

fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
ax[0].plot([r["epoch"] for r in log], [r["train_loss"] for r in log], marker="o"); ax[0].set_title("Training loss"); ax[0].set_xlabel("epoch")
ax[1].plot([r["epoch"] for r in log], [r["val_macro_f1"] for r in log], marker="o", label="macro-F1")
ax[1].plot([r["epoch"] for r in log], [r["val_acc"] for r in log], marker="s", label="accuracy"); ax[1].set_title("Validation"); ax[1].set_xlabel("epoch"); ax[1].legend()
plt.tight_layout(); plt.savefig(RESULTS / "training_curve.png", dpi=160); plt.close()

cm = confusion_matrix(te_y, pred, labels=list(range(num_labels)))
cmn = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
plt.figure(figsize=(7, 6)); plt.imshow(cmn, cmap="Blues", vmin=0, vmax=1); plt.colorbar(label="share of true class")
plt.xlabel("predicted intent (0-76)"); plt.ylabel("true intent (0-76)"); plt.title("Confusion matrix, test set (row-normalized)")
plt.tight_layout(); plt.savefig(RESULTS / "confusion_matrix.png", dpi=160); plt.close()

per_f1 = f1_score(te_y, pred, average=None, labels=list(range(num_labels)), zero_division=0)
worst = np.argsort(per_f1)[:15]
plt.figure(figsize=(7, 4.6)); plt.barh([labels[i] for i in worst][::-1], per_f1[worst][::-1], color="#c0504d")
plt.xlabel("F1 on the test set"); plt.title("15 weakest intents"); plt.xlim(0, 1)
plt.tight_layout(); plt.savefig(RESULTS / "worst_classes.png", dpi=160); plt.close()

pairs = [(labels[i], labels[j], int(cm[i, j])) for i in range(num_labels) for j in range(num_labels) if i != j and cm[i, j] > 0]
pairs.sort(key=lambda t: -t[2])
pd.DataFrame(pairs[:20], columns=["true_intent", "predicted_intent", "count"]).to_csv(RESULTS / "top_confusions.csv", index=False)

result = dict(
    model=MODEL_NAME, device=(torch.cuda.get_device_name(0) if use_amp else "cpu"),
    torch=torch.__version__, transformers=transformers.__version__,
    epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, max_len=args.max_len, optimizer="AdamW (wd 0.01), linear schedule, 10% warmup, bf16 autocast",
    parameters=n_params, steps_per_epoch=steps_per_epoch, total_steps=total_steps, best_epoch=best_epoch,
    mean_tokens_per_message=round(float(np.mean(lens)), 1),
    train_loop_time_s=round(train_time, 1), steps_per_second=round(total_steps / train_time, 1), model_load_time_s=round(load_time, 1),
    peak_vram_allocated_mb=round(peak_vram_alloc), peak_vram_reserved_mb=round(peak_vram_reserved), peak_ram_mb=round(peak_ram),
    model_size_fp32_mb=round(size_mb, 1), val_macro_f1=round(best_f1, 4),
    test_accuracy=round(float(acc), 4), test_macro_f1=round(float(macro_f1), 4),
    top_confusions=[f"{a} -> {b} ({c})" for a, b, c in pairs[:8]],
    weakest_intents=[f"{labels[i]} (F1 {per_f1[i]:.2f})" for i in worst[:8]],
)
(RESULTS / "distilbert_metrics.json").write_text(json.dumps(result, indent=2))
print("\n===== FOR THE REPORT (copy everything below) =====")
print(json.dumps(result, indent=2))
