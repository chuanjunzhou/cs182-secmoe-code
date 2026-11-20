#!/usr/bin/env bash
# Start OLMoE response generation (proposal step 1B) fully detached on the 4090 box.
# Refuses to start unless the GPU is essentially free. Extra arguments go to 02_generate_responses.py.
#   scripts/run_generation.sh --max-samples 64 --gen-dir data/gen_test64 --out data/test64.jsonl
#   scripts/run_generation.sh            # full run, about 57K generations; rerun to resume
# Follow progress with: tail -f <the log it prints>. The log ends with EXIT=<code>.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
FREE=$(/usr/lib/wsl/lib/nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
if [ "$FREE" -lt 21000 ]; then
  echo "GPU has only ${FREE} MiB free; something else is using it. Not starting." >&2
  exit 1
fi
LOG=${LOG:-logs/generate_$(date +%Y%m%d_%H%M%S).log}
ARGS="$*"
# A core limit of exactly 1 byte keeps a crashing process out of WSL's crash capture (a limit of 0 does not: the
# kernel ignores it for a piped core_pattern).
setsid -f bash -c "prlimit --pid \$\$ --core=1:1 2> /dev/null || ulimit -c 0; export HF_HUB_OFFLINE=1; .venv-vllm/bin/python -u scripts/02_generate_responses.py $ARGS > '$LOG' 2>&1; echo EXIT=\$? >> '$LOG'" < /dev/null > /dev/null 2>&1
echo "started; log: $LOG"
