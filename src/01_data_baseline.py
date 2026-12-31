"""Step 1: load BANKING77, check duplicates/leakage, split, train the TF-IDF + logistic regression baseline.

Run from the project root:  python src/01_data_baseline.py
Prints a block at the end ("FOR THE REPORT") with the numbers needed for Section 4.
"""
import json
import re
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import psutil
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split

SEED = 42
BASE = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/"
ROOT = Path(__file__).resolve().parent.parent
DATA, SPLITS, RESULTS, MODELS = ROOT / "data", ROOT / "data" / "splits", ROOT / "results", ROOT / "models"
for p in (DATA, SPLITS, RESULTS, MODELS):
    p.mkdir(parents=True, exist_ok=True)

proc = psutil.Process()
rss_start = proc.memory_info().rss / 1e6

# ---------------------------------------------------------------- 1. load
for name in ("train", "test"):
    f = DATA / f"{name}.csv"
    if not f.exists():
        print(f"downloading {name}.csv ...")
        pd.read_csv(BASE + f"{name}.csv").to_csv(f, index=False)
train_df = pd.read_csv(DATA / "train.csv")
test_df = pd.read_csv(DATA / "test.csv")
train_df["text"] = train_df["text"].astype(str)
test_df["text"] = test_df["text"].astype(str)

labels = sorted(train_df["category"].unique())
label2id = {l: i for i, l in enumerate(labels)}
(DATA / "labels.json").write_text(json.dumps(labels, indent=2))
train_df["label"] = train_df["category"].map(label2id)
test_df["label"] = test_df["category"].map(label2id)
assert test_df["label"].notna().all(), "test has labels that are not in train"

print(f"train rows: {len(train_df)}  test rows: {len(test_df)}  classes: {len(labels)}")
char_len = train_df["text"].str.len()
word_len = train_df["text"].str.split().str.len()
counts = train_df["category"].value_counts()
print(f"avg chars: {char_len.mean():.1f}  avg words: {word_len.mean():.1f}  max chars: {char_len.max()}")
print(f"examples per class (train): min {counts.min()}  max {counts.max()}")


# ---------------------------------------------------------------- 2. duplicates / leakage
def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s.lower())).strip()


train_df["norm"] = train_df["text"].map(norm)
test_df["norm"] = test_df["text"].map(norm)

n_dup_within_train = int(train_df.duplicated("norm").sum())
train_df = train_df.drop_duplicates("norm").reset_index(drop=True)

test_norms = set(test_df["norm"])
exact_leak = train_df["norm"].isin(test_norms)
n_exact_leak = int(exact_leak.sum())
train_df = train_df[~exact_leak].reset_index(drop=True)

# near-duplicates: TF-IDF cosine similarity >= 0.95 between a train text and any test text
vec_dup = TfidfVectorizer(ngram_range=(1, 2)).fit(pd.concat([train_df["norm"], test_df["norm"]]))
Xtr_d, Xte_d = vec_dup.transform(train_df["norm"]), vec_dup.transform(test_df["norm"])
max_sim = np.zeros(Xtr_d.shape[0])
for start in range(0, Xtr_d.shape[0], 1000):
    chunk = Xtr_d[start:start + 1000]
    max_sim[start:start + 1000] = (chunk @ Xte_d.T).max(axis=1).toarray().ravel()
near = max_sim >= 0.95
n_near_leak = int(near.sum())
train_df = train_df[~near].reset_index(drop=True)

print(f"removed from train: {n_dup_within_train} duplicates inside train, "
      f"{n_exact_leak} exact copies of test texts, {n_near_leak} near-copies of test texts (cos >= 0.95)")

# ---------------------------------------------------------------- 3. split
tr, va = train_test_split(train_df, test_size=0.10, stratify=train_df["label"], random_state=SEED)
cols = ["text", "category", "label"]
tr[cols].to_csv(SPLITS / "train.csv", index=False)
va[cols].to_csv(SPLITS / "val.csv", index=False)
test_df[cols].to_csv(SPLITS / "test.csv", index=False)
print(f"final split -> train {len(tr)}  validation {len(va)}  test {len(test_df)}")

# ---------------------------------------------------------------- 4. baseline
best = None
t_all = time.perf_counter()
for C in (1, 10, 100):
    t0 = time.perf_counter()
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    Xtr = vec.fit_transform(tr["text"])
    clf = LogisticRegression(C=C, max_iter=2000)
    clf.fit(Xtr, tr["label"])
    fit_time = time.perf_counter() - t0
    f1_val = f1_score(va["label"], clf.predict(vec.transform(va["text"])), average="macro")
    print(f"  baseline C={C:<4} val macro-F1 = {f1_val:.4f}  (fit {fit_time:.1f}s)")
    if best is None or f1_val > best["f1_val"]:
        best = dict(C=C, vec=vec, clf=clf, f1_val=f1_val, fit_time=fit_time)
total_time = time.perf_counter() - t_all

vec, clf = best["vec"], best["clf"]
Xte = vec.transform(test_df["text"])
pred = clf.predict(Xte)
acc = accuracy_score(test_df["label"], pred)
macro_f1 = f1_score(test_df["label"], pred, average="macro")
(RESULTS / "baseline_report.txt").write_text(
    classification_report(test_df["label"], pred, target_names=labels, digits=3))
joblib.dump({"vectorizer": vec, "model": clf}, MODELS / "baseline.joblib")

result = dict(
    train_rows=len(tr), val_rows=len(va), test_rows=len(test_df), classes=len(labels),
    removed_dup_in_train=n_dup_within_train, removed_exact_test_copies=n_exact_leak,
    removed_near_test_copies=n_near_leak, best_C=best["C"], val_macro_f1=round(best["f1_val"], 4),
    test_accuracy=round(acc, 4), test_macro_f1=round(macro_f1, 4),
    best_fit_time_s=round(best["fit_time"], 1), total_search_time_s=round(total_time, 1),
    avg_chars=round(char_len.mean(), 1),
    avg_words=round(word_len.mean(), 1), peak_rss_mb=round(proc.memory_info().rss / 1e6),
    start_rss_mb=round(rss_start),
)
(RESULTS / "baseline_metrics.json").write_text(json.dumps(result, indent=2))

print("\n===== FOR THE REPORT (copy everything below) =====")
print(json.dumps(result, indent=2))
