"""
make_space.py - package the web UI as a free Hugging Face Space (a permanent public demo link).

    python make_space.py --adapter YOUR-USERNAME/indian-sms-extractor-lora          # builds the folder space_build/
    $env:HF_TOKEN="hf_xxx"                                                          # (PowerShell) token with WRITE access
    python make_space.py --adapter YOUR-USERNAME/indian-sms-extractor-lora --space YOUR-USERNAME/indian-sms-extractor --upload

Run upload_to_hf.py first so the adapter exists on Hugging Face. The free Space runs on CPU, so each answer takes several seconds to a minute.
"""
import argparse, os, shutil

ap = argparse.ArgumentParser()
ap.add_argument("--adapter", required=True, help="Hugging Face repo id of the adapter, e.g. USERNAME/indian-sms-extractor-lora")
ap.add_argument("--out", default="space_build")
ap.add_argument("--space", help="USERNAME/NAME for the new Space (needed with --upload)")
ap.add_argument("--upload", action="store_true")
a = ap.parse_args()

FILES = ["app.py", "modeling.py", "metrics.py", "grounding.py", "schemas.py", "SUPPORTED.md"]
shutil.rmtree(a.out, ignore_errors=True); os.makedirs(a.out)
for f in FILES:
    shutil.copy(f, os.path.join(a.out, f))
app = open(os.path.join(a.out, "app.py"), encoding="utf-8").read()
assert 'os.environ.get("ADAPTER", "outputs/adapter")' in app, "app.py is not the expected version"
open(os.path.join(a.out, "app.py"), "w", encoding="utf-8").write(app.replace('os.environ.get("ADAPTER", "outputs/adapter")', f'os.environ.get("ADAPTER", "{a.adapter}")'))
open(os.path.join(a.out, "requirements.txt"), "w").write("torch\ntransformers\npeft\naccelerate\n")
open(os.path.join(a.out, "README.md"), "w", encoding="utf-8").write(f"""---
title: Indian SMS and Document Extractor
emoji: 🏦
colorFrom: blue
colorTo: green
sdk: gradio
app_file: app.py
pinned: false
---

# Indian SMS and document extractor

Turns a message into clean JSON with a fine-tuned Qwen2.5-1.5B (LoRA adapter: `{a.adapter}`). Best on Indian bank and UPI SMS; the second tab lists exactly what it works on.
This demo runs on a free CPU, so an answer can take up to a minute. **Do not paste real personal data.** The model is a research project, not for financial or legal decisions.
""")
print("built", a.out, "->", sorted(os.listdir(a.out)))
if a.upload:
    assert a.space, "give --space USERNAME/NAME with --upload"
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    api.create_repo(a.space, repo_type="space", space_sdk="gradio", exist_ok=True)
    api.upload_folder(folder_path=a.out, repo_id=a.space, repo_type="space", commit_message="Gradio demo")
    print("uploaded: https://huggingface.co/spaces/" + a.space)
