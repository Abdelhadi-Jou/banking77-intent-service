"""Step 4: publish the model (PyTorch + ONNX FP32 + ONNX INT8) and the model card on the Hugging Face Hub.

Run from the project root (after step 3):
    python src/04_upload_hf.py

The access token is read from the HF_TOKEN environment variable, or typed when the script asks for it
(the typing is hidden). Never write the token into a file or into the repository.
"""
import os
import shutil
from getpass import getpass
from pathlib import Path

from huggingface_hub import HfApi

REPO_ID = "Abdelhadi04/banking77-distilbert"
ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "distilbert_banking77"
ONNX_DIR = ROOT / "models" / "onnx"
CARD = ROOT / "docs" / "model_card.md"
STAGE = ROOT / "hf_upload"

token = os.environ.get("HF_TOKEN") or getpass("Paste your Hugging Face WRITE token (hidden): ").strip()

# ---- collect exactly the files that belong in the repository
if STAGE.exists():
    shutil.rmtree(STAGE)
(STAGE / "onnx").mkdir(parents=True)
for name in ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"):
    shutil.copy2(MODEL_DIR / name, STAGE / name)
for name in ("model_fp32.onnx", "model_int8.onnx", "labels.json"):
    shutil.copy2(ONNX_DIR / name, STAGE / "onnx" / name)
shutil.copy2(CARD, STAGE / "README.md")

total = sum(f.stat().st_size for f in STAGE.rglob("*") if f.is_file()) / 1e6
print(f"files to upload ({total:.0f} MB):")
for f in sorted(STAGE.rglob("*")):
    if f.is_file():
        print(f"  {f.relative_to(STAGE)}  ({f.stat().st_size / 1e6:.1f} MB)")

# ---- create the repository (public) and upload
api = HfApi(token=token)
print("logged in as:", api.whoami()["name"])
api.create_repo(REPO_ID, repo_type="model", private=False, exist_ok=True)
api.upload_folder(folder_path=str(STAGE), repo_id=REPO_ID, repo_type="model",
                  commit_message="Add fine-tuned DistilBERT, ONNX FP32 and INT8 models, and model card")

info = api.model_info(REPO_ID)
print("\nDone. Repository:", f"https://huggingface.co/{REPO_ID}", "| private:", info.private)
print("files on the Hub:", sorted(s.rfilename for s in info.siblings))
