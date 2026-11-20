#!/usr/bin/env bash
# Train the LoRA baselines and evaluate each one right after it trains, back to back and detached:
#   setsid -f scripts/run_baselines.sh "lora64 64 --micro-split 2" "lora11 11" < /dev/null > /dev/null 2>&1
# Each argument is "name rank [extra 07_train_lora.py options]". Rank 64 needs --micro-split 2: its 612M parameters
# and their gradients leave too little of the 24 GB for full micro-batches (the run then spills into shared
# system memory and crawls instead of failing).
# Progress: logs/baselines_chain.log, logs/train_<name>.log, logs/eval_<name>.log. Ends with CHAIN_DONE.
# Evaluation uses the same subsets as the other runs and the Qwen2.5-32B judge, into outputs/<name>_judge32b/.
# On this box a Python process started within seconds of a large CUDA process exiting can segfault at
# start-up, so every step is followed by a pause and a process that dies before its marker line is retried.
set -u
cd "$(dirname "$0")/.."
# A crash must not go to WSL's crash capture, which writes 0.2 to 3 GB to the Windows disk per crash. Its core_pattern
# is a pipe, and for a pipe the kernel ignores a core limit of 0; exactly 1 byte is its "do not pipe" value
# (fs/coredump.c). bash's ulimit counts in blocks, so prlimit sets it.
prlimit --pid $$ --core=1:1 2> /dev/null || ulimit -c 0
ulimit -n 65536  # expandable segments hold one file descriptor per mapped chunk under WSL; 1,024 runs out near 20 GiB
export HF_HUB_OFFLINE=1
# Only for training. Exported to the evaluation it made the 32B judge fail to load with a CUDA out-of-memory
# error from cuMemSetAccess (2026-11-13), so the vLLM processes must not inherit it.
TRAIN_ENV="PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
PAUSE=20
CHAIN=logs/baselines_chain.log
mkdir -p logs
# The VM must not look idle to WSL while the chain lives (scripts/keep_busy.sh has the why; it does nothing off WSL).
[ "${KEEP_BUSY:-1}" = 1 ] && command -v setsid > /dev/null && setsid -f scripts/keep_busy.sh $$ < /dev/null > /dev/null 2>&1
say() { echo "$(date +%H:%M:%S) $*" >> "$CHAIN"; }

attempt() {  # attempt LOG MARKER command...: retry while the process fails before printing MARKER
  local log=$1 marker=$2 rc=1 try
  shift 2
  for try in 1 2 3 4; do
    "$@" > "$log" 2>&1
    rc=$?
    echo "EXIT=$rc" >> "$log"
    [ $rc -eq 0 ] && return 0
    grep -q "$marker" "$log" && return $rc  # it got going and then failed: a real error
    say "start-up failure (exit $rc) on try $try: ${*:1:4} ..."
    sleep $PAUSE
  done
  return $rc
}

# PyTorch's cap is 0.90 of the card and the judge's budget 0.88. At 0.92 with no cap the 32B judge overfills the card
# while it loads, and on 2026-11-15 it hung there on every load (docs/layer_budget.md has the measurements). With the
# budget at the cap itself it ran out of memory at its first step on every load on 2026-11-16.
TORCH_CAP=0.90
JUDGE_MEM=0.88
JUDGE="--judge vllm --judge-model Qwen/Qwen2.5-32B-Instruct-AWQ --judge-gpu-mem $JUDGE_MEM --judge-max-model-len 6144 --judge-enforce-eager --judge-max-batched-tokens 4096 --judge-max-num-seqs 16"
# A stage is retried twelve times, after the first three every three minutes (process starts fail in bursts here),
# and a stage that writes nothing to its log for five minutes is stopped and retried.
RETRY="--stage-retries 12 --stage-pause $PAUSE --stage-long-pause 180 --stage-stall 300 --torch-mem-cap $TORCH_CAP"
say "chain started: $*"
for spec in "$@"; do
  set -- $spec
  name=$1 rank=$2
  shift 2
  say "training $name (rank $rank) $*"
  if ! attempt logs/train_$name.log "schedule:" env $TRAIN_ENV .venv/bin/python -u scripts/07_train_lora.py --name "$name" --rank "$rank" --eval-every 10 "$@"; then
    say "TRAIN_FAILED $name"
    sleep $PAUSE
    continue
  fi
  say "trained $name: $(grep -E '^validation SecPO loss:' logs/train_$name.log | tail -n 1)"
  sleep $PAUSE
  COMMON="--model outputs/$name/merged --name ${name}_judge32b --offline --gen-backend vllm --gsm8k-backend vllm $RETRY"
  .venv-vllm/bin/python scripts/03_evaluate.py $COMMON --tasks gsm8k > logs/eval_$name.log 2>&1
  sleep $PAUSE
  .venv-vllm/bin/python scripts/03_evaluate.py $COMMON $JUDGE --tasks sep,heldout --sep-static >> logs/eval_$name.log 2>&1
  say "evaluated $name (exit $?): $(grep -E 'Held-out injection ASR' outputs/${name}_judge32b/metrics.md 2>/dev/null | head -n 1)"
  sleep $PAUSE
done
say "CHAIN_DONE"
