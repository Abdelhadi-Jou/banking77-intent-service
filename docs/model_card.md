---
language: en
license: apache-2.0
library_name: transformers
pipeline_tag: text-classification
base_model: distilbert/distilbert-base-uncased
datasets:
- PolyAI/banking77
metrics:
- accuracy
- f1
tags:
- intent-detection
- banking
- text-classification
- onnx
- quantization
---

# DistilBERT fine-tuned on BANKING77 (banking intent detection)

This model reads a short customer message about banking, for example *"My card has not arrived yet"*, and predicts which of **77 intents** it belongs to (here: `card_arrival`). It was built for a university course project (Computing Systems for Data Science and AI, Al-Ahliyya Amman University) that covers hardware assessment, quantization and deployment.

This is a coursework model. It is **not meant for real financial decisions** (see Limitations).

## What is in this repository

| Path | Content |
|---|---|
| `model.safetensors`, `config.json` | Fine-tuned PyTorch model (FP32, 268 MB) |
| `tokenizer.json`, `tokenizer_config.json` | Tokenizer (DistilBERT uncased) |
| `onnx/model_fp32.onnx` | ONNX export, FP32 (268 MB) |
| `onnx/model_int8.onnx` | **ONNX INT8 dynamic quantization (67 MB)** |
| `onnx/labels.json` | The 77 intent names, in model output order |

## How to use

With Transformers (FP32):

```python
from transformers import pipeline
clf = pipeline("text-classification", model="Abdelhadi04/banking77-distilbert")
print(clf("My card has not arrived yet"))
```

With the INT8 model, without PyTorch (only `onnxruntime`, `tokenizers`, `numpy`, `huggingface_hub`):

```python
import json
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

repo = "Abdelhadi04/banking77-distilbert"
tok = Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json"))
tok.enable_truncation(max_length=64)
labels = json.load(open(hf_hub_download(repo, "onnx/labels.json")))
sess = ort.InferenceSession(hf_hub_download(repo, "onnx/model_int8.onnx"), providers=["CPUExecutionProvider"])

enc = tok.encode("My card has not arrived yet")
logits = sess.run(None, {"input_ids": np.array([enc.ids], dtype=np.int64),
                         "attention_mask": np.array([enc.attention_mask], dtype=np.int64)})[0]
print(labels[int(logits.argmax(-1)[0])])
```

## Training data

[BANKING77](https://huggingface.co/datasets/PolyAI/banking77) (Casanueva et al., 2020), license **CC BY 4.0**: 13,083 English customer-service messages in 77 intents (official split 10,003 train / 3,080 test).

Preparation: duplicates inside the training data and exact or near copies (TF-IDF cosine similarity >= 0.95) of test messages were removed from the training data (78 messages). The remaining training data was split 90/10 (stratified, seed 42) into 8,932 training and 993 validation messages. The official test set (3,080 messages) was kept whole and used once at the end.

## Training procedure

- Base model: `distilbert/distilbert-base-uncased` (Apache 2.0), all weights fine-tuned, new 77-class head.
- 4 epochs, batch size 32, AdamW (learning rate 5e-5, weight decay 0.01), linear schedule with 10% warmup, bf16 mixed precision, maximum length 64 tokens, seed 42.
- The epoch with the best validation macro-F1 (epoch 3) was kept.
- Hardware: NVIDIA GeForce RTX 4060 Ti (8 GB), about 55 s of pure training. Peak GPU memory allocated: 1,365 MB.

## Results (test set, 3,080 messages)

| Model | Accuracy | Macro-F1 | Size (MB) | CPU latency, 4 threads (ms) |
|---|---|---|---|---|
| Baseline: TF-IDF + logistic regression | 89.06% | 0.8907 | n/a | n/a |
| DistilBERT, FP32 (ONNX) | 91.36% | 0.9134 | 268.2 | 6.51 |
| DistilBERT, INT8 (ONNX, dynamic) | 90.88% | 0.9088 | 67.4 | 2.60 |

INT8 is 75% smaller and about 60% faster on CPU than FP32, for a loss of 0.49 points of accuracy. It predicts the same intent as the FP32 model for 97.66% of the test messages. Latency is the mean time for one message including tokenization (300 test messages, Intel Core i5-14400F).

## Limitations

- English only, and only one domain (online banking) with 77 fixed intents. There is no "unknown" class, so off-topic messages are still forced into one of the 77 intents.
- The weakest intents are pairs that are close in meaning, for example `why_verify_identity` (F1 0.71) being confused with `verify_my_identity`.
- Short messages carry little context, and some messages could fairly belong to two intents.
- INT8 quantization costs about 0.5 points of accuracy.
- Not for automated financial decisions. A person should review the result.

## License and citations

- This model: Apache 2.0. Dataset: CC BY 4.0, credited to PolyAI.
- Casanueva et al., "Efficient Intent Detection with Dual Sentence Encoders", 2020, arXiv:2003.04807.
- Sanh et al., "DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter", 2019, arXiv:1910.01108.
- Code: https://github.com/Abdelhadi-Jou/banking77-intent-service
