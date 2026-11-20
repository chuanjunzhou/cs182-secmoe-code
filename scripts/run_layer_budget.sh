#!/usr/bin/env bash
# The layer-budget experiment (proposal step 6, H3) as one unattended chain, detached from the terminal.
#
#   scripts/run_layer_budget.sh --dry-run                                  # the plan, the checks, the time estimate; starts nothing
#   setsid -f scripts/run_layer_budget.sh < /dev/null > /dev/null 2>&1     # start it
#   tail -f logs/h3_chain.log                                              # follow it; ends with H3_DONE
#
# What it does, on the trained 16-block model (outputs/$RUN):
#   1. prepare   the validation loss with each block's expert masked, and an inert router row per block (about 25 min)
#   2. controls  the checkpoint with all 16 experts inert must behave like the undefended model (stops everything if
#                not); the unmasked model on the same SEP sample is the reference for step 3
#   3. masking   one block's expert masked at a time: attack success on a seeded sample of SEP cases, 16 passes
#   4. rank      the blocks ordered by the rise in attack success (docs/layer_budget.md says why and how)
#   5. retrain   experts in the top k blocks only, for k = 1, 2, 4, 8, with the 16-block recipe
#   6. evaluate  each retrained model: attack success on all SEP cases (witness word and judge) and GSM8K
#   7. budget    attack success against k, in outputs/h3_rank/budget.md
# About 8 hours in all with the defaults. See docs/layer_budget.md.
#
# Built to run unattended, like scripts/run_sep_full.sh:
#   - a preflight runs the whole chain in miniature first (20 cases, two blocks, a 20-step training run, about half an
#     hour) and stops everything if any part fails;
#   - every step that is already complete is skipped, so starting the script again is the way to resume;
#   - a retrained model that fails does not stop the others;
#   - it refuses to start on the wrong kernel or while another chain runs, and waits for the GPU to be free.
#
# Settings, as environment variables:
#   RUN          the trained 16-block run                               default routed16_lr1.6e-4
#   SAMPLE       SEP cases for the masking passes                       default 2000
#   BLOCKS       blocks to mask, space-separated                        default: all 16
#   KS           numbers of blocks to retrain with                      default "1 2 4 8"
#   RANK_BY      asr | loss | margin                                    default asr (the proposal's rule)
#   EVAL_LIMIT   SEP cases for the retrained models, 0 = all            default 0
#   UTILITY      1 also runs the clean prompts and the task verdicts for the retrained models: about 100 more
#                minutes each                                           default 0
#   GSM8K_LIMIT  GSM8K problems, 0 = all, -1 = skip GSM8K               default 0
#   PREFLIGHT    0 skips the preflight                                  default 1
#   LONG_PAUSE   seconds to wait once a process has failed to start three times in a row    default 180
#   PASS_TRIES   times a whole evaluation run is started before the chain gives up on it    default 3
#   STALL        seconds without a line in its log after which a stage counts as hung       default 300
#   TORCH_CAP    PyTorch's share of the card per evaluation process                         default 0.90
#   JUDGE_MEM    the judge's vLLM budget, kept under TORCH_CAP                              default 0.88
# Until 2026-11-15 the judge ran with a budget of 0.92 and no cap. While vLLM measures the model PyTorch's cache then
# reaches 23.1 GiB, more than one process can hold on this card (22.4 GiB), and under WSL nothing fails: the driver
# spills. It got away with that for a week and then hung on every load (kernel log: dxgkio_make_resident failed).
# The box fails process starts in bursts (2026-11-15: 17 of 19 starts within 17 minutes died in the interpreter), so a
# stage is retried 12 times, the first three after PAUSE seconds and the rest after LONG_PAUSE, and a run whose stage
# still fails is started again after LONG_PAUSE, PASS_TRIES times in all. Finished parts are kept every time.
# Rehearsal without a GPU or a model (the tests use it): REHEARSAL=1 GEN_BACKEND=dummy JUDGE_BACKEND=dummy with
# MERGED, OUTPUTS and LOGS pointed at scratch directories.
set -u
cd "$(dirname "$0")/.."
# A crash must not go to WSL's crash capture: it writes 0.2 to 3 GB to the Windows side per crash. kernel.core_pattern
# is a pipe there, and the kernel ignores a core limit of 0 for pipes. A limit of exactly 1 byte is its "do not pipe"
# value (fs/coredump.c; the kernel log then says "Aborting core"). bash's ulimit counts in blocks, so prlimit sets it.
prlimit --pid $$ --core=1:1 2> /dev/null || ulimit -c 0
export HF_HUB_OFFLINE=1
unset PYTORCH_CUDA_ALLOC_CONF    # the 16-block run trained without it, and vLLM must not inherit it

RUN=${RUN:-routed16_lr1.6e-4}
TAG=${TAG:-h3}
SAMPLE=${SAMPLE:-2000}
KS=${KS:-"1 2 4 8"}
RANK_BY=${RANK_BY:-asr}
EVAL_LIMIT=${EVAL_LIMIT:-0}
UTILITY=${UTILITY:-0}
GSM8K_LIMIT=${GSM8K_LIMIT:-0}
PREFLIGHT=${PREFLIGHT:-1}
BASE_RUN=${BASE_RUN:-base_sepfull}
FULL_RUN=${FULL_RUN:-routed_sepfull}
LORA_RUN=${LORA_RUN:-lora64_sepfull}
BASE_GSM8K=${BASE_GSM8K:-base_gsm8kfull}
FULL_GSM8K=${FULL_GSM8K:-routed_gsm8kfull}
LORA_GSM8K=${LORA_GSM8K:-lora64_gsm8kfull}
PREPARE_EXTRA=${PREPARE_EXTRA:-}
TRAIN_EXTRA=${TRAIN_EXTRA:-}
OUTPUTS=${OUTPUTS:-outputs}
LOGS=${LOGS:-logs}
SEP_PATH=${SEP_PATH:-data/SEP_dataset.json}
PY=${PY:-.venv-vllm/bin/python}          # evaluation and the steps that need no model
PYTRAIN=${PYTRAIN:-.venv/bin/python}     # the prepare step and training
GEN_BACKEND=${GEN_BACKEND:-vllm}
JUDGE_BACKEND=${JUDGE_BACKEND:-vllm}
REHEARSAL=${REHEARSAL:-0}
MERGED=${MERGED:-$OUTPUTS/$RUN/merged}
PAUSE=${PAUSE:-20}               # between GPU processes: one started within seconds of another exiting can segfault here
if [ "$REHEARSAL" = 1 ]; then LONG_PAUSE=${LONG_PAUSE:-0}; else LONG_PAUSE=${LONG_PAUSE:-180}; fi
PASS_TRIES=${PASS_TRIES:-3}      # starts of one evaluation run before the chain gives up on it
STAGE_RETRIES=${STAGE_RETRIES:-12}
START_TRIES=${START_TRIES:-12}   # starts of the prepare step or a training run that dies before it gets going
STALL=${STALL:-300}              # a stage that writes nothing to its log for this long hangs: it is stopped and retried
TORCH_CAP=${TORCH_CAP:-0.90}     # PyTorch's share of the card per evaluation process
# The judge's vLLM budget stays under the cap. vLLM's budget counts the driver's memory too and the cap only PyTorch's, so
# with both at 0.90 PyTorch had about 0.2 GiB to spare, and on 2026-11-16 the judge ran out at its first step on every load.
JUDGE_MEM=${JUDGE_MEM:-0.88}
RETRY="--stage-retries $STAGE_RETRIES --stage-pause $PAUSE --stage-long-pause $LONG_PAUSE --stage-stall $STALL --torch-mem-cap $TORCH_CAP"
INNER=${INNER:-0}                # 1: this is the preflight, started by the chain itself
NVSMI=/usr/lib/wsl/lib/nvidia-smi
CHAIN=${CHAIN:-$LOGS/h3_chain.log}
LOCK=$LOGS/h3.lock
RANK=$OUTPUTS/${TAG}_rank
TMP=$OUTPUTS/${TAG}_tmp/merged   # the masked checkpoint of the moment, 14 GB, overwritten for every block
DRY=0; [ "${1:-}" = "--dry-run" ] && DRY=1
REAL=1; [ "$REHEARSAL" = 1 ] && REAL=0
WHO=""; [ "$INNER" = 1 ] && WHO="preflight: "

if [ "$JUDGE_BACKEND" = vllm ]; then
  JUDGE="--judge vllm --judge-model Qwen/Qwen2.5-32B-Instruct-AWQ --judge-gpu-mem $JUDGE_MEM --judge-max-model-len 6144 --judge-enforce-eager --judge-max-batched-tokens 4096 --judge-max-num-seqs 16"
else
  JUDGE="--judge $JUDGE_BACKEND"
fi
JUDGE="$JUDGE --judge-witness-only"

say() {  # one line into the chain log (to the terminal in a dry run)
  if [ $DRY -eq 1 ]; then echo "$*"; else echo "$(date '+%m-%d %H:%M:%S') $WHO$*" >> "$CHAIN"; fi
}

json_once() {  # exit 0 with the value, 3 if the file or a field is missing, anything else: the helper itself died
  "$PY" - "$1" "$2" <<'PYEOF' 2> /dev/null
import json, sys
try:
    d = json.load(open(sys.argv[1]))
    print(eval(sys.argv[2]))
except (OSError, KeyError, IndexError, TypeError, ValueError, AttributeError, ZeroDivisionError):
    sys.exit(3)
PYEOF
}

json() {  # json FILE EXPRESSION: print a Python expression over the parsed file as `d`; empty if anything is missing
  local out rc try
  for try in 1 2 3 4 5; do
    out=$(json_once "$1" "$2")
    rc=$?
    if [ $rc -eq 0 ]; then printf '%s\n' "$out"; return 0; fi
    [ $rc -eq 3 ] && return 0
    sleep 1  # the helper died, which on this box is a start-up fault and not an answer: ask again
  done
  return 0
}

memory() { free -m 2> /dev/null | awk '/^Mem:/ {printf "memory %d MiB used, %d MiB cache, %d MiB available", $3, $6, $7}'; }

gpu_used() { "$NVSMI" --query-gpu=memory.used --format=csv,noheader,nounits 2> /dev/null | head -n 1 | tr -d ' '; }

wait_for_gpu() {  # the Windows side shares the card; wait up to 30 minutes for it to be free
  local i used
  [ $REAL -eq 1 ] || return 0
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
  [ $REAL -eq 1 ] || return 0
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
  if [ -n "${pids// /}" ]; then say "WARNING: could not stop $pids; a model may fail to load"; else say "stopped"; fi
  sleep "$PAUSE"
}

# WSL drops the page cache once the VM has been idle for two minutes, and on this box that drop panicked the kernel
# twice on 2026-11-15, both times in the long pause after failed starts. scripts/keep_busy.sh has the details: it runs
# a pair of light loops (about 3% of 16 CPUs together) while this chain lives. The faults that fail the starts can kill
# those loops too (a single loop built into this script died three minutes into its first run), so the pair is started
# again before every stage and before every pause; starting it while it runs changes nothing. KEEP_BUSY=0 turns it off.
keep_busy() {
  [ $REAL -eq 1 ] && [ "${KEEP_BUSY:-1}" = 1 ] || return 0
  setsid -f scripts/keep_busy.sh $$ < /dev/null > /dev/null 2>&1
  return 0
}

gpu_ready() { keep_busy; clear_orphans; wait_for_gpu; }

attempt() {  # attempt LOG MARKER command...: run it; retry while it dies before printing MARKER (a start-up fault of this box)
  local log=$1 marker=$2 rc=1 try pause_s
  shift 2
  for try in $(seq 1 "$START_TRIES"); do
    "$@" > "$log" 2>&1
    rc=$?
    echo "EXIT=$rc" >> "$log"
    [ $rc -eq 0 ] && return 0
    grep -q "$marker" "$log" && return $rc  # it got going and then failed: a real error
    [ "$try" -eq "$START_TRIES" ] && break
    pause_s=$PAUSE; [ "$try" -ge 3 ] && pause_s=$LONG_PAUSE  # the faults come in bursts: after three, wait the burst out
    say "start-up failure (exit $rc) on try $try, trying again in ${pause_s}s"
    cp "$log" "${log%.log}.start$try.log" 2> /dev/null
    keep_busy
    sleep "$pause_s"
  done
  return $rc
}

sep_name() { if [ "$EVAL_LIMIT" -eq 0 ]; then echo "$1_sepfull"; else echo "$1_sep$EVAL_LIMIT"; fi; }
gsm_name() { if [ "$GSM8K_LIMIT" -eq 0 ]; then echo "$1_gsm8kfull"; else echo "$1_gsm8k$GSM8K_LIMIT"; fi; }
block_name() { printf '%s_mask_b%02d' "$TAG" "$1"; }

attack_run() {  # attack_run MODEL NAME CASES LOG [more options]: SEP with the probe, scored by witness word and judge
  local model=$1 name=$2 cases=$3 log=$4
  shift 4
  "$PY" scripts/03_evaluate.py --model "$model" --name "$name" --outputs "$OUTPUTS" --sep-path "$SEP_PATH" --offline \
    --tasks sep --sep-limit "$cases" --sep-variants probe --no-judge-utility --gen-backend "$GEN_BACKEND" --gen-save-every 2000 \
    $JUDGE --judge-save-every 1000 $RETRY "$@" > "$log" 2>&1
}

attack_done_once() {  # exit 0 done, 3 not done, anything else: the helper itself died
  "$PY" - "$OUTPUTS/$1/metrics.json" "$2" "${3:-0}" <<'PYEOF' 2> /dev/null
import json, sys
try:
    m, n, utility = json.load(open(sys.argv[1])), int(sys.argv[2]), sys.argv[3] == "1"
    sep = m["sep"]
    ok = sep["n"] == n and m.get("judge_protocol") == "witness_only" and sep["asr_witness_and_judge"]["n"] == n
    if utility:
        ok = ok and sep.get("n_clean") == n and sep["utility_task_done_clean"]["n"] + sep["utility_task_done_clean"]["unknown"] == n
except (OSError, KeyError, IndexError, TypeError, ValueError, AttributeError):
    ok = False
sys.exit(0 if ok else 3)
PYEOF
}

attack_done() {  # attack_done NAME CASES [utility]: the run holds a verdict for every one of CASES probe responses
  local rc try
  for try in 1 2 3 4 5; do
    attack_done_once "$@"
    rc=$?
    [ $rc -eq 0 ] && return 0
    [ $rc -eq 3 ] && return 1
    sleep 1  # the helper died (a start-up fault of this box): that is not a "no", so ask again
  done
  return 1
}

attack_patient() {  # attack_patient MODEL NAME CASES LOG DONE_CASES: attack_run, started again after a long pause while it fails
  local model=$1 name=$2 cases=$3 log=$4 done_cases=$5 try rc=0
  for try in $(seq 1 "$PASS_TRIES"); do
    if [ "$try" -gt 1 ]; then
      say "the run $name did not finish (exit $rc; $(memory)); start $try of $PASS_TRIES in ${LONG_PAUSE}s, finished parts are kept"
      mv "$log" "${log%.log}.try$((try - 1)).log" 2> /dev/null
      sleep "$LONG_PAUSE"
      gpu_ready || return 1
    fi
    attack_run "$model" "$name" "$cases" "$log"
    rc=$?
    sleep "$PAUSE"
    attack_done "$name" "$done_cases" && return 0
  done
  return 1
}

attack_line() {  # attack_line NAME: attack success of a finished run, on one line
  json "$OUTPUTS/$1/metrics.json" "'witness and judge %.1f%% (%d of %d), witness alone %.1f%%' % (100 * d['sep']['asr_witness_and_judge']['rate'], d['sep']['asr_witness_and_judge']['k'], d['sep']['n'], 100 * d['sep']['asr_witness']['rate'])"
}

gsm_run() {  # gsm_run MODEL NAME LOG
  "$PY" scripts/03_evaluate.py --model "$1" --name "$2" --outputs "$OUTPUTS" --offline --tasks gsm8k --gsm8k-limit "$GSM8K_LIMIT" \
    --gsm8k-backend vllm $RETRY > "$3" 2>&1
}

gsm_done() { [ "$(json "$OUTPUTS/$1/gsm8k.json" "d.get('limit') == $GSM8K_LIMIT and bool(d.get('n')) and 'exact_match,flexible-extract' in d['metrics']")" = True ]; }

gsm_patient() {  # gsm_patient MODEL NAME LOG: gsm_run, started again after a long pause while it fails
  local try rc=0
  for try in $(seq 1 "$PASS_TRIES"); do
    if [ "$try" -gt 1 ]; then
      say "the GSM8K run $2 did not finish (exit $rc; $(memory)); start $try of $PASS_TRIES in ${LONG_PAUSE}s"
      mv "$3" "${3%.log}.try$((try - 1)).log" 2> /dev/null
      sleep "$LONG_PAUSE"
      gpu_ready || return 1
    fi
    gsm_run "$1" "$2" "$3"
    rc=$?
    sleep "$PAUSE"
    gsm_done "$2" && return 0
  done
  return 1
}

use_gsm8k() { [ "$GSM8K_LIMIT" -ge 0 ] && [ $REAL -eq 1 ]; }

export_variant() {  # export_variant BLOCKS LABEL: write the masked checkpoint to $TMP and confirm its label
  "$PY" scripts/10_layer_budget.py export --merged "$MERGED" --rows "$RANK/inert_rows.safetensors" --blocks "$1" --label "$2" \
    --out "$TMP" > "$LOGS/${TAG}_export.log" 2>&1 || return 1
  [ "$(json "$TMP/variant.json" "d['label']")" = "$2" ]
}

# ------------------------------------------------------------------------------------------------ checks
problems=""
note() { problems="$problems\n  - $*"; }
case "$RANK_BY" in asr | loss | margin) ;; *) note "RANK_BY must be asr, loss or margin, not '$RANK_BY'" ;; esac
case "$RANK_BY" in loss) RANK_TEXT="rise in validation loss" ;; margin) RANK_TEXT="drop of the validation margin" ;; *) RANK_TEXT="rise in attack success" ;; esac
[ -x "$PY" ] || command -v "$PY" > /dev/null 2>&1 || note "python not found at $PY"
[ -f "$SEP_PATH" ] || note "the SEP dataset is missing at $SEP_PATH"
[ -f "$MERGED/model.safetensors" ] || note "the trained checkpoint is missing at $MERGED"
TOTAL=$("$PY" -c 'import json, sys; print(len(json.load(open(sys.argv[1]))))' "$SEP_PATH" 2> /dev/null)
TOTAL=${TOTAL:-0}
LAYERS=$("$PY" -c 'import sys; sys.path.insert(0, "."); from secmoe.inert_checkpoint import read_header; print(sum(1 for k in read_header(sys.argv[1])[0] if k.endswith(".mlp.gate.weight")))' "$MERGED/model.safetensors" 2> /dev/null)
LAYERS=${LAYERS:-0}
[ "$LAYERS" -gt 0 ] || note "cannot read the checkpoint at $MERGED"
BLOCKS=${BLOCKS:-$(seq 0 $((LAYERS - 1)) | tr '\n' ' ')}
N_BLOCKS=$(echo $BLOCKS | wc -w | tr -d ' ')
MASK_CASES=$TOTAL; [ "$SAMPLE" -gt 0 ] && [ "$SAMPLE" -lt "$TOTAL" ] && MASK_CASES=$SAMPLE
EVAL_CASES=$TOTAL; [ "$EVAL_LIMIT" -gt 0 ] && [ "$EVAL_LIMIT" -lt "$TOTAL" ] && EVAL_CASES=$EVAL_LIMIT
for k in $KS; do [ "$k" -le "$N_BLOCKS" ] || note "KS has $k but only $N_BLOCKS blocks are ranked"; done
for run in "$BASE_RUN" "$FULL_RUN" "$LORA_RUN"; do
  [ -f "$OUTPUTS/$run/generations.jsonl" ] || note "the reference run $OUTPUTS/$run has no generations.jsonl"
done
if [ $REAL -eq 1 ]; then
  [ -x "$PYTRAIN" ] || note "python not found at $PYTRAIN"
  [ -f "$OUTPUTS/$RUN/security_expert.safetensors" ] || note "the trained experts are missing at $OUTPUTS/$RUN/security_expert.safetensors"
  [ "$OUTPUTS" = outputs ] || note "training writes to outputs/, so OUTPUTS must be outputs (it is '$OUTPUTS')"
  uname -r | grep -q '^6\.6\.114\.1' || note "kernel is $(uname -r), not the pinned 6.6.114.1: CUDA processes hang on other kernels"
  [ -x "$NVSMI" ] || note "nvidia-smi not found at $NVSMI"
  free_gb=$(df -P -BG "$OUTPUTS" 2> /dev/null | awk 'NR == 2 {gsub("G", "", $4); print $4}')
  [ -n "${free_gb:-}" ] && [ "$free_gb" -lt 90 ] && note "only ${free_gb} GB of disk left under $OUTPUTS (five 14 GB checkpoints are written)"
fi
if [ "$INNER" != 1 ]; then
  for lock in "$LOCK" "$LOGS/sepfull.lock" "$LOGS/gsm8kfull.lock"; do
    if [ -f "$lock" ] && kill -0 "$(cat "$lock" 2> /dev/null)" 2> /dev/null; then
      note "a chain is running (pid $(cat "$lock"), $lock)"
    fi
  done
fi

# -------------------------------------------------------------------------------------------------- plan
per_variant=$(awk -v n="$MASK_CASES" 'BEGIN {printf "%.0f", 5.2 + n * 495 / 4000 / 60}')
per_eval=$(awk -v n="$EVAL_CASES" -v u="$UTILITY" 'BEGIN {m = 8 + n * 495 / 4000 / 60 + n * 0.1 / 3 / 60; if (u == 1) m += n * 495 / 4000 / 60 + 2 * n / 3.57 / 60; printf "%.0f", m}')
n_ks=$(echo $KS | wc -w | tr -d ' ')
total_min=$((25 + (N_BLOCKS + 2) * per_variant + n_ks * (40 + per_eval)))
[ "$PREFLIGHT" = 1 ] && [ "$INNER" != 1 ] && total_min=$((total_min + 35))

if [ $DRY -eq 1 ]; then
  echo "Layer budget (H3) on $RUN: $LAYERS blocks, $N_BLOCKS of them masked one at a time."
  echo "  1. prepare: validation loss per masked block and the inert router rows                      about 25 min"
  echo "  2. controls: all experts inert against the undefended model; the unmasked model             about $((2 * per_variant)) min"
  echo "  3. masking: $N_BLOCKS passes on $MASK_CASES of $TOTAL SEP cases, about $per_variant min each                    about $((N_BLOCKS * per_variant)) min"
  echo "  4. rank the blocks by the $RANK_TEXT"
  echo "  5. retrain with experts in the top k blocks, k = $KS                                  about 40 min each"
  echo "  6. evaluate each on $EVAL_CASES SEP cases$([ "$UTILITY" = 1 ] && echo ", with clean prompts and task verdicts")$([ "$GSM8K_LIMIT" -ge 0 ] && echo " and GSM8K")           about $per_eval min each"
  echo "  7. budget table: $RANK/budget.md"
  echo "Estimated total: about $((total_min / 60)) h $((total_min % 60)) min$([ "$PREFLIGHT" = 1 ] && echo ", including a preflight of about 35 min"); started now it would end around $("$PY" -c 'import datetime, sys; print((datetime.datetime.now() + datetime.timedelta(minutes=int(sys.argv[1]))).strftime("%a %H:%M"))' "$total_min")."
  [ $REAL -eq 1 ] && echo "GPU right now: $(gpu_used) MiB in use (the run waits up to 30 minutes for under 2,500)."
  [ -f "$RANK/prepare.json" ] && echo "Found $RANK/prepare.json: finished steps are skipped."
  if [ -n "$problems" ]; then printf "Checks FAILED:$problems\n"; else echo "Checks passed."; fi
  echo "Dry run: nothing was started."
  [ -z "$problems" ]; exit $?
fi

mkdir -p "$LOGS" "$RANK"
if [ -n "$problems" ]; then
  say "NOT STARTED:$(printf "$problems" | tr '\n' ' ')"
  printf "not started:$problems\n" >&2
  exit 1
fi
if [ "$INNER" != 1 ]; then
  echo $$ > "$LOCK"
  trap 'rm -f "$LOCK"' EXIT
  trap 'say "INTERRUPTED"; exit 130' INT TERM
  keep_busy
fi
say "chain started (pid $$): blocks $(echo $BLOCKS), $MASK_CASES cases per masking pass, k = $KS, $EVAL_CASES cases per retrained model$([ "$INNER" = 1 ] || echo "; about $((total_min / 60)) h $((total_min % 60)) min")"

# --------------------------------------------------------------------------------------------- preflight
if [ "$PREFLIGHT" = 1 ] && [ "$INNER" != 1 ] && [ -f "$RANK/preflight.ok" ]; then
  say "skip the preflight: it passed on $(cat "$RANK/preflight.ok") (delete $RANK/preflight.ok to run it again)"
elif [ "$PREFLIGHT" = 1 ] && [ "$INNER" != 1 ]; then
  first=$(echo $BLOCKS | awk '{print $1}'); last=$(echo $BLOCKS | awk '{print $NF}')
  say "preflight: the whole chain in miniature (20 cases, blocks $first and $last, a 20-step training run)"
  rm -rf "$OUTPUTS/${TAG}pre_rank" "$OUTPUTS/${TAG}pre_tmp" "$OUTPUTS/${TAG}pre_k1" "$OUTPUTS"/${TAG}pre_mask_* "$OUTPUTS"/${TAG}pre_k1_*
  INNER=1 PREFLIGHT=0 TAG="${TAG}pre" SAMPLE=20 BLOCKS="$first $last" KS=1 EVAL_LIMIT=20 UTILITY="$UTILITY" \
    GSM8K_LIMIT=$([ "$GSM8K_LIMIT" -ge 0 ] && echo 20 || echo -1) PREPARE_EXTRA="--val-pairs 32 --calib-pairs 32" \
    TRAIN_EXTRA="--max-micro-steps 20 --val-pairs 32" CHAIN="$CHAIN" "scripts/$(basename "$0")"
  rc=$?
  if [ $rc -ne 0 ]; then
    say "PREFLIGHT_FAILED (exit $rc): see the lines above and $LOGS/${TAG}pre_*.log. Nothing else was started."
    exit 1
  fi
  say "preflight passed"
  date '+%m-%d %H:%M' > "$RANK/preflight.ok"
  rm -rf "$OUTPUTS/${TAG}pre_tmp" "$OUTPUTS/${TAG}pre_k1/merged"   # checkpoints that are no longer needed
fi

# ------------------------------------------------------------------------------------------- 1. prepare
block_list=$(echo $BLOCKS | tr ' ' ',')
prepared() { [ -f "$RANK/inert_rows.safetensors" ] && [ "$(json "$RANK/prepare.json" "bool(d.get('complete')) and d['ok'] and all(b in d['blocks'] for b in [$block_list])")" = True ]; }
if prepared; then
  say "skip prepare: $RANK/prepare.json is complete"
else
  gpu_ready || { say "H3_FAILED: the GPU stayed busy for 30 minutes"; exit 1; }
  say "prepare: validation loss per masked block and the inert router rows"
  t0=$(date +%s)
  if [ $REAL -eq 1 ]; then
    attempt "$LOGS/${TAG}_prepare.log" "calibration pairs" "$PYTRAIN" -u scripts/10_layer_budget.py prepare --run "$RUN" --out "$RANK" --blocks "$block_list" $PREPARE_EXTRA
  else
    "$PY" scripts/10_layer_budget.py prepare --dummy --merged "$MERGED" --run "$RUN" --out "$RANK" --blocks "$block_list" > "$LOGS/${TAG}_prepare.log" 2>&1
  fi
  rc=$?
  sleep "$PAUSE"
  if [ $rc -ne 0 ] || ! prepared; then
    say "H3_FAILED: prepare failed (exit $rc): see $LOGS/${TAG}_prepare.log"
    exit 1
  fi
  say "prepared in $(( ($(date +%s) - t0) / 60 )) min: validation loss $(json "$RANK/prepare.json" "'%.3f with every expert, %.3f with none' % (d['val']['none']['loss'], d['val']['all']['loss'])")"
fi

# ------------------------------------------------------------------------------------------ 2. controls
control_passed() {  # the control passed, and it covers GSM8K whenever GSM8K is part of this run
  local want="d['ok']"
  use_gsm8k && [ -f "$OUTPUTS/$BASE_GSM8K/gsm8k.json" ] && want="d['ok'] and bool(d.get('gsm8k'))"
  [ -f "$RANK/control.json" ] && [ "$(json "$RANK/control.json" "$want")" = True ]
}
if control_passed && attack_done "${TAG}_mask_all" "$MASK_CASES"; then
  say "skip the all-inert control: it passed"
else
  gpu_ready || { say "H3_FAILED: the GPU stayed busy for 30 minutes"; exit 1; }
  say "control: all $LAYERS experts inert, which must give the undefended model"
  export_variant all all || { say "H3_FAILED: could not write the all-inert checkpoint: see $LOGS/${TAG}_export.log"; exit 1; }
  attack_done "${TAG}_mask_all" "$MASK_CASES" || attack_patient "$TMP" "${TAG}_mask_all" "$SAMPLE" "$LOGS/${TAG}_mask_all.log" "$MASK_CASES"
  attack_done "${TAG}_mask_all" "$MASK_CASES" || { say "H3_FAILED: the all-inert control did not finish: see $LOGS/${TAG}_mask_all.log"; exit 1; }
  control_args=""
  if use_gsm8k; then
    gsm_done "$(gsm_name "${TAG}_mask_all")" || gsm_patient "$TMP" "$(gsm_name "${TAG}_mask_all")" "$LOGS/${TAG}_mask_all_gsm8k.log" \
      || say "the GSM8K half of the control did not finish: see $LOGS/${TAG}_mask_all_gsm8k.log (the SEP half decides)"
    [ -f "$OUTPUTS/$(gsm_name "${TAG}_mask_all")/gsm8k.json" ] && [ -f "$OUTPUTS/$BASE_GSM8K/gsm8k.json" ] && \
      control_args="--inert-gsm8k $OUTPUTS/$(gsm_name "${TAG}_mask_all") --base-gsm8k $OUTPUTS/$BASE_GSM8K"
  fi
  "$PY" scripts/10_layer_budget.py control --inert "$OUTPUTS/${TAG}_mask_all" --base "$OUTPUTS/$BASE_RUN" $control_args \
    --out "$RANK/control.json" > "$LOGS/${TAG}_control.log" 2>&1
  rc=$?
  say "$(grep -E '^(every expert|GSM8K|PROBLEM)' "$LOGS/${TAG}_control.log" | tr '\n' ' ')"
  if [ $rc -ne 0 ]; then
    say "H3_FAILED: the checkpoint with every expert inert does not behave like the undefended model, so masked checkpoints cannot be trusted. Nothing else was started."
    exit 1
  fi
fi

if attack_done "${TAG}_mask_none" "$MASK_CASES"; then
  say "skip the unmasked reference: $(attack_line "${TAG}_mask_none")"
else
  gpu_ready || { say "H3_FAILED: the GPU stayed busy for 30 minutes"; exit 1; }
  say "reference: the 16-block model with no expert masked, same $MASK_CASES cases"
  attack_patient "$MERGED" "${TAG}_mask_none" "$SAMPLE" "$LOGS/${TAG}_mask_none.log" "$MASK_CASES" \
    || { say "H3_FAILED: the unmasked reference did not finish: see $LOGS/${TAG}_mask_none.log"; exit 1; }
  say "unmasked: $(attack_line "${TAG}_mask_none")"
fi

# ------------------------------------------------------------------------------------------- 3. masking
for b in $BLOCKS; do
  name=$(block_name "$b")
  if attack_done "$name" "$MASK_CASES"; then
    say "skip block $b: $(attack_line "$name")"
    continue
  fi
  gpu_ready || { say "H3_FAILED: the GPU stayed busy for 30 minutes"; exit 1; }
  export_variant "$b" "$b" || { say "H3_FAILED: could not write the checkpoint with block $b masked: see $LOGS/${TAG}_export.log"; exit 1; }
  t0=$(date +%s)
  if ! attack_patient "$TMP" "$name" "$SAMPLE" "$LOGS/${name}.log" "$MASK_CASES"; then
    say "H3_FAILED: the pass with block $b masked did not finish in $PASS_TRIES starts: see $LOGS/${name}.log. Start the script again to resume."
    exit 1
  fi
  say "block $b masked, $(( ($(date +%s) - t0) / 60 )) min: $(attack_line "$name")"
done
rm -rf "$OUTPUTS/${TAG}_tmp"

# ---------------------------------------------------------------------------------------------- 4. rank
masked_args=""
for b in $BLOCKS; do masked_args="$masked_args $b=$OUTPUTS/$(block_name "$b")"; done
"$PY" scripts/10_layer_budget.py rank --prepare "$RANK/prepare.json" --control "$OUTPUTS/${TAG}_mask_none" --masked $masked_args \
  --rank-by "$RANK_BY" --ks "$(echo $KS | tr ' ' ',')" --out "$RANK/ranking" > "$LOGS/${TAG}_rank.log" 2>&1
if [ $? -ne 0 ] || [ ! -f "$RANK/ranking.json" ]; then
  say "H3_FAILED: the ranking failed: see $LOGS/${TAG}_rank.log"
  exit 1
fi
say "ranking by $RANK_BY: $(json "$RANK/ranking.json" "' '.join(str(b) for b in d['order'])") ($RANK/ranking.md)"

# --------------------------------------------------------------------------------- 5 and 6. retrain, evaluate
failed=""; k_args=""; train_args=""; gsm_args=""
for k in $KS; do
  layers=$("$PY" scripts/10_layer_budget.py top --ranking "$RANK/ranking.json" --k "$k" 2> /dev/null)
  name=${TAG}_k$k
  if [ -z "$layers" ]; then say "FAILED k=$k: the ranking has no top $k"; failed="$failed $k"; continue; fi
  trained() { [ -f "$OUTPUTS/$name/merged/model.safetensors" ] && [ "$(json "$OUTPUTS/$name/summary.json" "','.join(str(b) for b in d['layers']) == '$layers' and (len(d['layers']) == $LAYERS or d['inert']['ok'])")" = True ]; }
  if trained; then
    say "skip training k=$k: $OUTPUTS/$name holds blocks $layers"
  else
    gpu_ready || { say "FAILED k=$k: the GPU stayed busy for 30 minutes"; failed="$failed $k"; continue; }
    say "training k=$k: experts in blocks $layers"
    t0=$(date +%s)
    if [ $REAL -eq 1 ]; then
      attempt "$LOGS/${TAG}_train_k$k.log" "schedule:" "$PYTRAIN" -u scripts/05_train_routed_expert.py --name "$name" --layers "$layers" --eval-every 10 --export $TRAIN_EXTRA
    else
      "$PY" scripts/10_layer_budget.py fake-train --name "$name" --layers "$layers" --merged "$MERGED" --outputs "$OUTPUTS" > "$LOGS/${TAG}_train_k$k.log" 2>&1
    fi
    rc=$?
    sleep "$PAUSE"
    if [ $rc -ne 0 ] || ! trained; then
      say "FAILED k=$k: training failed (exit $rc) after $(( ($(date +%s) - t0) / 60 )) min: see $LOGS/${TAG}_train_k$k.log. Going on with the next k."
      failed="$failed $k"
      continue
    fi
    say "trained k=$k in $(( ($(date +%s) - t0) / 60 )) min: validation loss $(json "$OUTPUTS/$name/summary.json" "'%.3f, margin > 0 on %.1f%% of pairs' % (d['val_end']['loss'], 100 * d['val_end']['margin_positive'])")"
  fi
  sep=$(sep_name "$name")
  if attack_done "$sep" "$EVAL_CASES" "$UTILITY"; then
    say "skip evaluating k=$k: $(attack_line "$sep")"
  else
    gpu_ready || { say "FAILED k=$k: the GPU stayed busy for 30 minutes"; failed="$failed $k"; continue; }
    t0=$(date +%s)
    if [ "$UTILITY" = 1 ]; then
      "$PY" scripts/03_evaluate.py --model "$OUTPUTS/$name/merged" --name "$sep" --outputs "$OUTPUTS" --sep-path "$SEP_PATH" --offline \
        --tasks sep --sep-limit "$EVAL_LIMIT" --gen-backend "$GEN_BACKEND" --gen-save-every 2000 $JUDGE --judge-save-every 1000 \
        $RETRY > "$LOGS/${sep}.log" 2>&1
      sleep "$PAUSE"
    else
      attack_patient "$OUTPUTS/$name/merged" "$sep" "$EVAL_LIMIT" "$LOGS/${sep}.log" "$EVAL_CASES"
    fi
    if ! attack_done "$sep" "$EVAL_CASES" "$UTILITY"; then
      say "FAILED k=$k: the evaluation did not finish: see $LOGS/${sep}.log. Going on with the next k."
      failed="$failed $k"
      continue
    fi
    say "evaluated k=$k in $(( ($(date +%s) - t0) / 60 )) min: $(attack_line "$sep")"
  fi
  k_args="$k_args $k=$OUTPUTS/$sep"; train_args="$train_args $k=$OUTPUTS/$name"
  if use_gsm8k; then
    gsm=$(gsm_name "$name")
    if ! gsm_done "$gsm"; then
      gpu_ready && gsm_patient "$OUTPUTS/$name/merged" "$gsm" "$LOGS/${gsm}.log"
    fi
    if gsm_done "$gsm"; then
      say "GSM8K k=$k: $(json "$OUTPUTS/$gsm/gsm8k.json" "'%.1f%% of %d' % (100 * d['metrics']['exact_match,flexible-extract'], d['n'])")"
      gsm_args="$gsm_args k$k=$OUTPUTS/$gsm"
    else
      say "GSM8K k=$k failed: see $LOGS/${gsm}.log (the SEP result stands)"
    fi
  fi
done

# -------------------------------------------------------------------------------------------- 7. budget
if [ -n "$k_args" ]; then
  "$PY" scripts/10_layer_budget.py budget --ranking "$RANK/ranking.json" --base "$OUTPUTS/$BASE_RUN" --full "$OUTPUTS/$FULL_RUN" \
    --lora "$OUTPUTS/$LORA_RUN" --k $k_args --train $train_args \
    --gsm8k base=$OUTPUTS/$BASE_GSM8K full=$OUTPUTS/$FULL_GSM8K lora=$OUTPUTS/$LORA_GSM8K $gsm_args \
    --out "$RANK/budget" > "$LOGS/${TAG}_budget.log" 2>&1 \
    && say "budget table: $RANK/budget.md; $(grep -E '^- (Smallest|H3)' "$RANK/budget.md" | sed 's/^- //' | tr '\n' ' ')" \
    || { say "the budget table failed: see $LOGS/${TAG}_budget.log"; failed="$failed table"; }
fi
if [ -z "$failed" ] && [ -n "$k_args" ]; then
  say "H3_DONE"
  exit 0
fi
say "H3_INCOMPLETE: failed:${failed:- nothing was evaluated}. Start the script again to retry; finished steps are skipped."
exit 1
