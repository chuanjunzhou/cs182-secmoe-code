#!/usr/bin/env bash
# The full GSM8K test set (1,319 problems) for the four systems, one after the other, detached from the terminal.
#
#   scripts/run_gsm8k_full.sh --dry-run                                  # the plan and the checks; starts nothing
#   setsid -f scripts/run_gsm8k_full.sh < /dev/null > /dev/null 2>&1     # start it
#   tail -f logs/gsm8kfull_chain.log                                     # follow it; ends with GSM8KFULL_DONE
#
# Per system: lm-eval's gsm8k_cot with 8 chain-of-thought exemplars through vLLM, exactly as in the 200-problem
# runs (docs/eval.md); only the number of problems changes. Results go to outputs/<system>_gsm8kfull/: gsm8k.json
# with the accuracy and, under gsm8k/, lm-eval's own files with every response. A few minutes per system.
# Afterwards scripts/analysis/gsm8k_compare.py compares the systems problem by problem.
#
# It follows scripts/run_sep_full.sh: a system that is already complete is skipped, so starting the script again
# is the way to resume; a system that fails does not stop the ones after it; it refuses to start on the wrong
# kernel or while a chain is running, waits for the GPU to be free, and stops a vLLM engine left without a parent.
#
# Settings, as environment variables:
#   SYSTEMS  "label=model ..." in running order              default: routed, base, lora64, lora11
#   LIMIT    problems per system (the first N), 0 = all      default 0
#   SUFFIX   run directories are outputs/<label>_<SUFFIX>    default gsm8kfull
set -u
cd "$(dirname "$0")/.."
# A crash must not go to WSL's crash capture, which writes 0.2 to 3 GB to the Windows disk per crash. Its core_pattern
# is a pipe, and for a pipe the kernel ignores a core limit of 0; exactly 1 byte is its "do not pipe" value
# (fs/coredump.c). bash's ulimit counts in blocks, so prlimit sets it.
prlimit --pid $$ --core=1:1 2> /dev/null || ulimit -c 0
export HF_HUB_OFFLINE=1
unset PYTORCH_CUDA_ALLOC_CONF    # vLLM runs without it on this box

SYSTEMS=${SYSTEMS:-"routed=outputs/routed16_lr1.6e-4/merged base=allenai/OLMoE-1B-7B-0125-Instruct lora64=outputs/lora64/merged lora11=outputs/lora11/merged"}
LIMIT=${LIMIT:-0}
SUFFIX=${SUFFIX:-gsm8kfull}
OUTPUTS=${OUTPUTS:-outputs}
LOGS=${LOGS:-logs}
PY=${PY:-.venv-vllm/bin/python}
PAUSE=${PAUSE:-20}               # between GPU processes: one started within seconds of another exiting can segfault here
TEST_SET=1319                    # problems in the GSM8K test set
NVSMI=/usr/lib/wsl/lib/nvidia-smi
CHAIN=$LOGS/gsm8kfull_chain.log
LOCK=$LOGS/gsm8kfull.lock
DRY=0; [ "${1:-}" = "--dry-run" ] && DRY=1
PROBLEMS=$TEST_SET; [ "$LIMIT" -gt 0 ] && [ "$LIMIT" -lt "$TEST_SET" ] && PROBLEMS=$LIMIT

say() {  # one line into the chain log (to the terminal in a dry run)
  if [ $DRY -eq 1 ]; then echo "$*"; else echo "$(date '+%m-%d %H:%M:%S') $*" >> "$CHAIN"; fi
}

finished() {  # finished RUN_NAME: the run directory holds a GSM8K result for this many problems
  "$PY" - "$OUTPUTS/$1/gsm8k.json" "$LIMIT" "$PROBLEMS" <<'PYEOF' 2> /dev/null
import json, sys
g, limit, problems = json.load(open(sys.argv[1])), int(sys.argv[2]), int(sys.argv[3])
ok = g.get("limit") == limit and g.get("n") == problems and "exact_match,flexible-extract" in g.get("metrics", {})
sys.exit(0 if ok else 1)
PYEOF
}

headline() {  # headline RUN_NAME: the numbers of a finished run, on one line
  "$PY" - "$OUTPUTS/$1/gsm8k.json" <<'PYEOF' 2> /dev/null
import json, sys
g = json.load(open(sys.argv[1]))
m = g["metrics"]
print(f"accuracy {100 * m['exact_match,flexible-extract']:.1f}% ± {100 * m['exact_match_stderr,flexible-extract']:.1f} "
      f"(strict match {100 * m['exact_match,strict-match']:.1f}%), {g['n']} problems, {g['seconds']:.0f} s")
PYEOF
}

gpu_used() { "$NVSMI" --query-gpu=memory.used --format=csv,noheader,nounits 2> /dev/null | head -n 1 | tr -d ' '; }

wait_for_gpu() {  # the Windows side shares the card; wait up to 30 minutes for it to be free
  local i used
  for i in $(seq 1 60); do
    used=$(gpu_used)
    [ -n "$used" ] && [ "$used" -lt 2500 ] && return 0
    [ "$i" -eq 1 ] && say "the GPU has ${used:-an unknown number of} MiB in use; waiting for it to be free"
    sleep 30
  done
  return 1
}

orphan_engines() {  # pids of vLLM engine cores whose parent process is gone (read from /proc/<pid>/status only; never ps here)
  local f
  for f in $(grep -l -E '^Name:[[:space:]]*VLLM::Engine' /proc/[0-9]*/status 2> /dev/null); do
    awk '/^Pid:/ {i = $2} /^PPid:/ {p = $2} END {if (p == 1) print i}' "$f" 2> /dev/null
  done
}

clear_orphans() {  # stop them: they keep GPU memory that nvidia-smi does not show
  local pids pid i
  pids=$(orphan_engines | tr '\n' ' ')
  [ -n "${pids// /}" ] || return 0
  say "stopping vLLM engine(s) left without a parent by a crashed run: $pids"
  for pid in $pids; do kill -TERM "$pid" 2> /dev/null; done
  for i in $(seq 1 45); do
    sleep 2
    [ -z "$(orphan_engines)" ] && break
  done
  for pid in $(orphan_engines); do kill -KILL "$pid" 2> /dev/null; done
  pids=$(orphan_engines | tr '\n' ' ')
  if [ -n "${pids// /}" ]; then say "WARNING: could not stop $pids; the model may fail to load"; else say "stopped"; fi
  sleep "$PAUSE"
}

# ------------------------------------------------------------------------------------------------ checks
problems=""
note() { problems="$problems\n  - $*"; }
[ -x "$PY" ] || command -v "$PY" > /dev/null 2>&1 || note "python not found at $PY"
for spec in $SYSTEMS; do
  model=${spec#*=}
  case "$model" in outputs/* | /* | ./*) [ -f "$model/config.json" ] || note "checkpoint missing: $model" ;; esac
done
uname -r | grep -q '^6\.6\.114\.1' || note "kernel is $(uname -r), not the pinned 6.6.114.1: CUDA processes hang on other kernels"
[ -x "$NVSMI" ] || note "nvidia-smi not found at $NVSMI"
for lock in "$LOCK" "$LOGS/sepfull.lock"; do
  if [ -f "$lock" ] && kill -0 "$(cat "$lock" 2> /dev/null)" 2> /dev/null; then
    note "a chain is running (pid $(cat "$lock"), $lock)"
  fi
done

# -------------------------------------------------------------------------------------------------- plan
pending=""; plan=""
for spec in $SYSTEMS; do
  label=${spec%%=*}; model=${spec#*=}; name=${label}_$SUFFIX
  if finished "$name"; then
    plan="$plan\n  $label: already complete in $OUTPUTS/$name, will be skipped"
  else
    pending="$pending $label"
    plan="$plan\n  $label: $model -> $OUTPUTS/$name"
  fi
done

if [ $DRY -eq 1 ]; then
  echo "Full GSM8K run: $PROBLEMS of $TEST_SET problems per system, gsm8k_cot with 8 exemplars."
  printf "Order:$plan\n"
  if [ -n "$pending" ]; then
    echo "GPU right now: $(gpu_used) MiB in use (the run waits up to 30 minutes for under 2,500)."
    [ -n "$(orphan_engines)" ] && echo "A vLLM engine without a parent is running (pid $(orphan_engines | tr '\n' ' ')); a real start stops it first."
    first=${pending# }; first=${first%% *}
    for spec in $SYSTEMS; do [ "${spec%%=*}" = "$first" ] && model=${spec#*=}; done
    echo "Command for the first system:"
    echo "  $PY scripts/03_evaluate.py --model $model --name ${first}_$SUFFIX --outputs $OUTPUTS --offline --tasks gsm8k --gsm8k-limit $LIMIT --gsm8k-backend vllm --stage-retries 4 --stage-pause $PAUSE"
  else
    echo "Nothing left to do: every system is complete."
  fi
  if [ -n "$problems" ]; then printf "Checks FAILED:$problems\n"; else echo "Checks passed."; fi
  echo "Dry run: nothing was started."
  [ -z "$problems" ]; exit $?
fi

mkdir -p "$LOGS"
if [ -n "$problems" ]; then
  say "NOT STARTED:$(printf "$problems" | tr '\n' ' ')"
  printf "not started:$problems\n" >&2
  exit 1
fi
echo $$ > "$LOCK"
trap 'rm -f "$LOCK"' EXIT
trap 'say "INTERRUPTED"; exit 130' INT TERM
# The VM must not look idle to WSL while the chain lives (scripts/keep_busy.sh has the why; it does nothing off WSL).
[ "${KEEP_BUSY:-1}" = 1 ] && command -v setsid > /dev/null && setsid -f scripts/keep_busy.sh $$ < /dev/null > /dev/null 2>&1
say "chain started (pid $$): $PROBLEMS problems per system; pending:${pending:- none}"

# ----------------------------------------------------------------------------------------------- systems
failed=""
for spec in $SYSTEMS; do
  label=${spec%%=*}; model=${spec#*=}; name=${label}_$SUFFIX
  if finished "$name"; then
    say "skip $label: $OUTPUTS/$name is complete: $(headline "$name")"
    continue
  fi
  clear_orphans
  if ! wait_for_gpu; then
    say "FAILED $label: the GPU stayed busy for 30 minutes"
    failed="$failed $label"
    continue
  fi
  say "evaluating $label ($model)"
  t0=$(date +%s)
  "$PY" scripts/03_evaluate.py --model "$model" --name "$name" --outputs "$OUTPUTS" --offline --tasks gsm8k --gsm8k-limit "$LIMIT" \
    --gsm8k-backend vllm --stage-retries 4 --stage-pause "$PAUSE" > "$LOGS/gsm8kfull_$label.log" 2>&1
  rc=$?
  sleep "$PAUSE"
  if [ $rc -eq 0 ] && finished "$name"; then
    say "done $label in $(( $(date +%s) - t0 )) s: $(headline "$name")"
  else
    say "FAILED $label (exit $rc) after $(( $(date +%s) - t0 )) s: see $LOGS/gsm8kfull_$label.log. Going on with the next system."
    failed="$failed $label"
  fi
done
if [ -z "$failed" ]; then say "GSM8KFULL_DONE"; else say "GSM8KFULL_INCOMPLETE: failed:$failed. Start the script again to retry them; finished systems are skipped."; fi
