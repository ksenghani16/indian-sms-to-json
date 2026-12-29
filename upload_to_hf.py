"""
upload_to_hf.py - publish the LoRA adapter and its model card on Hugging Face.

    1. Create a token with WRITE access at huggingface.co/settings/tokens (never paste it into a chat or a file you share).
    2. PowerShell:  $env:HF_TOKEN="hf_xxx"      Linux/macOS:  export HF_TOKEN=hf_xxx
    3. python upload_to_hf.py --repo YOUR-USERNAME/indian-sms-extractor-lora
       (add --dry_run first to see which files would be uploaded)
Edit MODEL_CARD.md first: replace YOUR-USERNAME / YOUR-REPO, check the base model's license, and add your GitHub link.
"""
import argparse, os, shutil, tempfile

ap = argparse.ArgumentParser()
ap.add_argument("--repo", required=True, help="USERNAME/NAME of the Hugging Face model repo")
ap.add_argument("--adapter", default="outputs/adapter")
ap.add_argument("--card", default="MODEL_CARD.md")
ap.add_argument("--private", action="store_true")
ap.add_argument("--dry_run", action="store_true")
a = ap.parse_args()

SKIP = {"training_args.bin", "README.md"}        # the training-args pickle is not needed; the auto README is replaced by our card
files = [f for f in sorted(os.listdir(a.adapter)) if f not in SKIP and not f.startswith("checkpoint")]
assert "adapter_model.safetensors" in files and "adapter_config.json" in files, f"{a.adapter} does not look like a LoRA adapter folder"
card = open(a.card, encoding="utf-8").read()
if "YOUR-USERNAME" in card or "YOUR-REPO" in card:
    print("WARNING: MODEL_CARD.md still contains YOUR-USERNAME / YOUR-REPO placeholders; edit it before publishing.")
print("files to upload:", files + ["README.md (model card)"])
if a.dry_run:
    raise SystemExit("dry run: nothing uploaded")

from huggingface_hub import HfApi
api = HfApi(token=os.environ.get("HF_TOKEN"))
api.create_repo(a.repo, exist_ok=True, private=a.private)
with tempfile.TemporaryDirectory() as tmp:
    for f in files:
        shutil.copy(os.path.join(a.adapter, f), os.path.join(tmp, f))
    with open(os.path.join(tmp, "README.md"), "w", encoding="utf-8") as fh:
        fh.write(card)
    api.upload_folder(folder_path=tmp, repo_id=a.repo, commit_message="LoRA adapter v4 and model card")
print("done: https://huggingface.co/" + a.repo)
