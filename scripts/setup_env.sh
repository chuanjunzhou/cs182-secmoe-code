#!/usr/bin/env bash
# One-time environment setup on the RTX 4090 box (WSL2 Ubuntu 22.04, no sudo needed).
# Needs uv (already installed there: ~/.local/bin/uv). Creates two self-contained envs:
#   .venv       training / analysis: torch 2.14 (cu130) + transformers 5.17 + peft 0.21
#   .venv-vllm  bulk generation and evaluation serving (vLLM pins its own torch)
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"
[ -d .venv ] || uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch==2.14.0 --index-url https://download.pytorch.org/whl/cu130
uv pip install --python .venv/bin/python -r requirements-train.txt
[ -d .venv-vllm ] || uv venv --python 3.12 .venv-vllm
uv pip install --python .venv-vllm/bin/python vllm
echo "done. activate with: source .venv/bin/activate"
