#!/usr/bin/env bash
# Download the frozen base model (12.9 GB), the SecPO training sets (~170 MB) into the HF cache,
# and the SEP benchmark (12 MB) into data/. Nothing here is gated; no HF token needed.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
$PY - <<'PY'
from huggingface_hub import snapshot_download
print(snapshot_download("allenai/OLMoE-1B-7B-0125-Instruct", allow_patterns=["*.json", "*.safetensors", "*.txt"]))
for d in ["Sizhe-Chen/Qwen3.6-27B-Instruct-SecPO-trainset", "Sizhe-Chen/Llama-3.1-8B-Instruct-SecPO-trainset"]:
    print(snapshot_download(d, repo_type="dataset"))
PY
mkdir -p data
[ -f data/SEP_dataset.json ] || curl -sL -o data/SEP_dataset.json \
  https://raw.githubusercontent.com/egozverev/Should-It-Be-Executed-Or-Processed/main/SEP_dataset/SEP_dataset.json
ls -la data/SEP_dataset.json
