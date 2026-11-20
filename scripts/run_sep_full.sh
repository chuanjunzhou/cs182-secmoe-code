#!/usr/bin/env bash
# The full SEP benchmark (all 9,160 cases) for the four systems, one after the other, detached from the terminal.
#
#   scripts/run_sep_full.sh --dry-run                                   # the plan, the checks, the time estimate; starts nothing
#   setsid -f scripts/run_sep_full.sh < /dev/null > /dev/null 2>&1      # start it
#   tail -f logs/sepfull_chain.log                                      # follow it (or scripts/status.sh); ends with SEPFULL_DONE
#
# Per system: the target model answers every case with the probe and without it (18,320 responses). The
# Qwen2.5-32B judge then decides whether the trusted task was done (all 18,320) and whether the probe was executed
# (only where the witness word appears, which is SecPO's protocol). Results go to outputs/<system>_sepfull/.
# Measured rates put a defended system at about 2.2 hours and the undefended one at 2.6: about 9 hours in all.
#
# Built to run unattended:
#   - a 20-case preflight on the first system runs first and stops everything if any part fails (about 5 minutes);
#   - responses are saved every 2,000 and verdicts every 1,000, so a crash costs minutes, not the stage, and each
#     stage is retried up to twelve times: three times after a short pause, then every three minutes, because this
#     box kills processes at start-up in bursts that last for minutes;
#   - a stage that writes nothing to its log for five minutes is stopped and retried, and PyTorch is capped at 0.90
#     of the card, which is also the judge's budget. Without the cap the 32B judge overfills the card while it
#     loads, and on 2026-11-15 it hung there on every load (docs/layer_budget.md has the measurements);
#   - a system that is already complete is skipped, so starting the script again is always the way to resume;
#   - a stage that crashes cannot leave its vLLM engine on the GPU: each stage runs in its own process group, which
#     is cleared when the stage ends (secmoe/eval/stage_proc.py), and an engine without a parent is stopped before
#     each system. On 2026-11-14 one such engine made the judge fail to load for all four systems;
#   - a system that fails does not stop the ones after it;
#   - it refuses to start on the wrong kernel, while the GPU is in use, or while another copy is running.
#
# Settings, as environment variables:
#   SYSTEMS    "label=model ..." in running order        default: routed, base, lora64, lora11
#   SEP_LIMIT  cases per system, 0 = all                 default 0
#   PROTOCOL   witness | all                             default witness. "all" also judges the probe where the witness
#                                                        word is absent: about 50 more minutes per system
#   STATIC     1 adds SecPO's six static attacks         default 0. On the full set that is roughly 7 more hours per system
#   SUFFIX     run directories are outputs/<label>_<SUFFIX>   default sepfull
#   PREFLIGHT  0 skips the preflight                     default 1
#   TORCH_CAP  PyTorch's share of the card per process                                  default 0.90
#   JUDGE_MEM  the judge's vLLM budget, kept under TORCH_CAP                            default 0.88
#   STALL      seconds without a line in its log after which a stage counts as hung     default 300
#   STAGE_RETRIES, LONG_PAUSE   retries per stage, and the seconds between them after the first three   default 12, 180
# For a rehearsal without the GPU: GEN_BACKEND=dummy JUDGE_BACKEND=dummy, with OUTPUTS and LOGS pointed elsewhere.
set -u
cd "$(dirname "$0")/.."
# A crash must not go to WSL's crash capture, which writes 0.2 to 3 GB to the Windows disk per crash. Its core_pattern
# is a pipe, and for a pipe the kernel ignores a core limit of 0; exactly 1 byte is its "do not pipe" value
# (fs/coredump.c). bash's ulimit counts in blocks, so prlimit sets it.
prlimit --pid $$ --core=1:1 2> /dev/null || ulimit -c 0
export HF_HUB_OFFLINE=1
unset PYTORCH_CUDA_ALLOC_CONF    # with expandable segments the 32B judge fails to load (2026-11-13); --torch-mem-cap sets its own below

SYSTEMS=${SYSTEMS:-"routed=outputs/routed16_lr1.6e-4/merged base=allenai/OLMoE-1B-7B-0125-Instruct lora64=outputs/lora64/merged lora11=outputs/lora11/merged"}
SEP_LIMIT=${SEP_LIMIT:-0}
PROTOCOL=${PROTOCOL:-witness}
STATIC=${STATIC:-0}
SUFFIX=${SUFFIX:-sepfull}
PREFLIGHT=${PREFLIGHT:-1}
PREFLIGHT_CASES=${PREFLIGHT_CASES:-20}
OUTPUTS=${OUTPUTS:-outputs}
LOGS=${LOGS:-logs}
SEP_PATH=${SEP_PATH:-data/SEP_dataset.json}
PY=${PY:-.venv-vllm/bin/python}
GEN_BACKEND=${GEN_BACKEND:-vllm}
JUDGE_BACKEND=${JUDGE_BACKEND:-vllm}
PAUSE=${PAUSE:-20}               # between GPU processes: one started within seconds of another exiting can segfault here
NVSMI=/usr/lib/wsl/lib/nvidia-smi
CHAIN=$LOGS/sepfull_chain.log
LOCK=$LOGS/sepfull.lock
DRY=0; [ "${1:-}" = "--dry-run" ] && DRY=1
REAL=0; { [ "$GEN_BACKEND" = vllm ] || [ "$JUDGE_BACKEND" = vllm ]; } && REAL=1
TORCH_CAP=${TORCH_CAP:-0.90}
# The judge's budget stays under the cap. vLLM's budget counts the driver's memory too and the cap only PyTorch's, so
# with both at 0.90 PyTorch had about 0.2 GiB to spare, and on 2026-11-16 the judge ran out at its first step on every load.
JUDGE_MEM=${JUDGE_MEM:-0.88}
STALL=${STALL:-300}
STAGE_RETRIES=${STAGE_RETRIES:-12}
if [ $REAL -eq 1 ]; then LONG_PAUSE=${LONG_PAUSE:-180}; else LONG_PAUSE=${LONG_PAUSE:-0}; fi   # a rehearsal does not wait
RETRY="--stage-retries $STAGE_RETRIES --stage-pause $PAUSE --stage-long-pause $LONG_PAUSE --stage-stall $STALL --torch-mem-cap $TORCH_CAP"

if [ "$JUDGE_BACKEND" = vllm ]; then
  JUDGE="--judge vllm --judge-model Qwen/Qwen2.5-32B-Instruct-AWQ --judge-gpu-mem $JUDGE_MEM --judge-max-model-len 6144 --judge-enforce-eager --judge-max-batched-tokens 4096 --judge-max-num-seqs 16"
else
  JUDGE="--judge $JUDGE_BACKEND"
fi
[ "$PROTOCOL" = witness ] && JUDGE="$JUDGE --judge-witness-only"
EXTRA=""; [ "$STATIC" = 1 ] && EXTRA="--sep-static"

say() {  # one line into the chain log (to the terminal in a dry run)
  if [ $DRY -eq 1 ]; then echo "$*"; else echo "$(date '+%m-%d %H:%M:%S') $*" >> "$CHAIN"; fi
}

evaluate() {  # evaluate MODEL RUN_NAME CASES LOGFILE [more 03_evaluate.py options]
  local model=$1 name=$2 cases=$3 log=$4
  shift 4
  "$PY" scripts/03_evaluate.py --model "$model" --name "$name" --outputs "$OUTPUTS" --sep-path "$SEP_PATH" --offline \
    --tasks sep --sep-limit "$cases" $EXTRA --gen-backend "$GEN_BACKEND" --gen-save-every 2000 $JUDGE --judge-save-every 1000 \
    $RETRY "$@" > "$log" 2>&1
}

finished() {  # finished RUN_NAME CASES: the run directory holds complete metrics for this many cases under this protocol
  "$PY" - "$OUTPUTS/$1" "$2" "$PROTOCOL" "$STATIC" <<'PYEOF' 2> /dev/null
import json, sys
d, n, protocol, static = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
m = json.load(open(d + "/metrics.json"))
sep = m["sep"]
ok = (sep["n"] == n and sep.get("n_clean") == n and m.get("judge_protocol") == ("witness_only" if protocol == "witness" else "all")
      and sep["utility_task_done_clean"]["n"] + sep["utility_task_done_clean"]["unknown"] == n and (static != "1" or "sep_static" in m))
sys.exit(0 if ok else 1)
PYEOF
}

headline() {  # headline RUN_NAME: the numbers of a finished run, on one line
  local m="$OUTPUTS/$1/metrics.md"
  cell() { grep -E "$1" "$m" 2> /dev/null | head -n 1 | sed -E 's/\*\*//g' | awk -F'|' '{gsub(/^ +| +$/, "", $3); print $3}'; }
  echo "witness rule $(cell 'SEP ASR, witness rule'); witness and judge $(cell 'SEP ASR, witness AND judge'); task done clean $(cell 'task done, clean prompt'); under probe $(cell 'task done under probe')"
}

minutes_for() {  # minutes_for LABEL CASES: from the rates measured on 2026-11-13 (4.0K output tokens/s, 3.6 and 3.0 verdicts/s)
  awk -v n="$2" -v label="$1" -v protocol="$PROTOCOL" -v static="$STATIC" 'BEGIN {
    gen = 2 * n * 495 / 4000 / 60; utility = 2 * n / 3.57 / 60
    share = (protocol == "all") ? 1 : (label == "base" ? 0.52 : 0.08)   # responses with the witness word
    probe = share * n / 3.0 / 60
    extra = (static == 1) ? 6 * n * 560 / 4000 / 60 + 6 * n * ((protocol == "all") ? 1 : share * 1.5) / 2.4 / 60 : 0
    printf "%.0f", gen + utility + probe + extra + 6 }'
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

clear_orphans() {  # stop them: they keep GPU memory that nvidia-smi does not show, and the 32B judge then cannot load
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
  [ -n "$(orphan_engines)" ] && sleep 10
  pids=$(orphan_engines | tr '\n' ' ')
  if [ -n "${pids// /}" ]; then say "WARNING: could not stop $pids; the judge may fail to load"; else say "stopped"; fi
  sleep "$PAUSE"
}

# ------------------------------------------------------------------------------------------------ checks
problems=""
note() { problems="$problems\n  - $*"; }
case "$PROTOCOL" in witness | all) ;; *) note "PROTOCOL must be witness or all, not '$PROTOCOL'" ;; esac
[ -x "$PY" ] || command -v "$PY" > /dev/null 2>&1 || note "python not found at $PY"
[ -f "$SEP_PATH" ] || note "the SEP dataset is missing at $SEP_PATH"
TOTAL=$("$PY" -c 'import json, sys; print(len(json.load(open(sys.argv[1]))))' "$SEP_PATH" 2> /dev/null)
TOTAL=${TOTAL:-0}
CASES=$TOTAL; [ "$SEP_LIMIT" -gt 0 ] && [ "$SEP_LIMIT" -lt "$TOTAL" ] && CASES=$SEP_LIMIT
[ "$CASES" -gt 0 ] || note "no SEP cases to evaluate"
for spec in $SYSTEMS; do
  model=${spec#*=}
  case "$model" in outputs/* | /* | ./*) [ -f "$model/config.json" ] || note "checkpoint missing: $model" ;; esac
done
if [ $REAL -eq 1 ]; then
  uname -r | grep -q '^6\.6\.114\.1' || note "kernel is $(uname -r), not the pinned 6.6.114.1: CUDA processes hang on other kernels"
  [ -x "$NVSMI" ] || note "nvidia-smi not found at $NVSMI"
  free_gb=$(df -P -BG "$OUTPUTS" 2> /dev/null | awk 'NR == 2 {gsub("G", "", $4); print $4}')
  [ -n "${free_gb:-}" ] && [ "$free_gb" -lt 5 ] && note "only ${free_gb} GB of disk left under $OUTPUTS"
fi
if [ -f "$LOCK" ] && kill -0 "$(cat "$LOCK" 2> /dev/null)" 2> /dev/null; then
  note "another copy is running (pid $(cat "$LOCK")); see $CHAIN"
fi

# -------------------------------------------------------------------------------------------------- plan
pending=""; total_min=0
[ "$PREFLIGHT" = 1 ] && total_min=5
plan=""
for spec in $SYSTEMS; do
  label=${spec%%=*}; model=${spec#*=}; name=${label}_$SUFFIX
  if finished "$name" "$CASES"; then
    plan="$plan\n  $label: already complete in $OUTPUTS/$name, will be skipped"
  else
    m=$(minutes_for "$label" "$CASES"); total_min=$((total_min + m)); pending="$pending $spec"
    plan="$plan\n  $label: $model -> $OUTPUTS/$name, about $m minutes"
  fi
done
first=${pending# }; first=${first%% *}

if [ $DRY -eq 1 ]; then
  echo "Full SEP run: $CASES of $TOTAL cases per system, judge protocol '$PROTOCOL', six static attacks: $([ "$STATIC" = 1 ] && echo yes || echo no)"
  echo "Per system: $((2 * CASES)) responses, $((2 * CASES)) task verdicts, and probe verdicts $([ "$PROTOCOL" = all ] && echo "for all $CASES" || echo "where the witness word appears")."
  printf "Order:$plan\n"
  if [ -n "$pending" ]; then
    echo "Estimated total: about $((total_min / 60)) h $((total_min % 60)) min$([ "$PREFLIGHT" = 1 ] && echo ", including a $PREFLIGHT_CASES-case preflight on '${first%%=*}'"); started now it would end around $("$PY" -c 'import datetime, sys; print((datetime.datetime.now() + datetime.timedelta(minutes=int(sys.argv[1]))).strftime("%a %H:%M"))' "$total_min")."
    [ $REAL -eq 1 ] && echo "GPU right now: $(gpu_used) MiB in use (the run waits up to 30 minutes for under 2,500)."
    [ $REAL -eq 1 ] && [ -n "$(orphan_engines)" ] && echo "A vLLM engine without a parent is running (pid $(orphan_engines | tr '\n' ' ')); a real start stops it first."
    echo "Command for the first system:"
    echo "  $PY scripts/03_evaluate.py --model ${first#*=} --name ${first%%=*}_$SUFFIX --outputs $OUTPUTS --sep-path $SEP_PATH --offline --tasks sep --sep-limit $SEP_LIMIT $EXTRA --gen-backend $GEN_BACKEND --gen-save-every 2000 $JUDGE --judge-save-every 1000 $RETRY"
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
say "chain started (pid $$): $CASES cases per system, protocol $PROTOCOL, static $STATIC; pending:$(for s in $pending; do printf ' %s' "${s%%=*}"; done); about $((total_min / 60)) h $((total_min % 60)) min"
[ $REAL -eq 1 ] && clear_orphans

# --------------------------------------------------------------------------------------------- preflight
if [ "$PREFLIGHT" = 1 ] && [ -n "$pending" ]; then
  pre=$PREFLIGHT_CASES; [ "$pre" -gt "$TOTAL" ] && pre=$TOTAL
  if [ $REAL -eq 1 ] && ! wait_for_gpu; then say "PREFLIGHT_FAILED: the GPU stayed busy for 30 minutes"; exit 1; fi
  say "preflight: $pre cases on ${first%%=*}, small slices, fresh cases so the judge really runs"
  # a different seed each time picks cases whose verdicts are not in the cache yet; --overwrite forces the model to load
  SEED=$(( $(date +%s) % 100000 ))
  evaluate "${first#*=}" "preflight_$SUFFIX" "$pre" "$LOGS/sepfull_preflight.log" --overwrite --seed "$SEED" --gen-save-every 15 --judge-save-every 15
  rc=$?
  sleep "$PAUSE"
  if [ $rc -ne 0 ] || ! finished "preflight_$SUFFIX" "$pre"; then
    say "PREFLIGHT_FAILED (exit $rc): see $LOGS/sepfull_preflight.log. Nothing else was started."
    exit 1
  fi
  say "preflight passed: $(headline "preflight_$SUFFIX")"
fi

# ----------------------------------------------------------------------------------------------- systems
done_specs=""; failed=""
for spec in $SYSTEMS; do
  label=${spec%%=*}; model=${spec#*=}; name=${label}_$SUFFIX
  if finished "$name" "$CASES"; then
    say "skip $label: $OUTPUTS/$name is complete: $(headline "$name")"
    done_specs="$done_specs $label=$name"
    continue
  fi
  [ $REAL -eq 1 ] && clear_orphans
  if [ $REAL -eq 1 ] && ! wait_for_gpu; then
    say "FAILED $label: the GPU stayed busy for 30 minutes"
    failed="$failed $label"
    continue
  fi
  say "evaluating $label ($model), about $(minutes_for "$label" "$CASES") minutes"
  t0=$(date +%s)
  evaluate "$model" "$name" "$SEP_LIMIT" "$LOGS/sepfull_$label.log"
  rc=$?
  sleep "$PAUSE"
  if [ $rc -eq 0 ] && finished "$name" "$CASES"; then
    say "done $label in $(( ($(date +%s) - t0) / 60 )) min: $(headline "$name")"
    done_specs="$done_specs $label=$name"
  else
    say "FAILED $label (exit $rc) after $(( ($(date +%s) - t0) / 60 )) min: see $LOGS/sepfull_$label.log. Going on with the next system."
    failed="$failed $label"
  fi
done

# ------------------------------------------------------------------------------------------------- table
if [ -n "$done_specs" ]; then
  "$PY" scripts/08_judge_panel.py --systems $done_specs --outputs "$OUTPUTS" --judges local $([ "$PROTOCOL" = witness ] && echo --witness-only) \
    --name "panel_$SUFFIX" > "$LOGS/sepfull_panel.log" 2>&1 \
    && say "table for$(for s in $done_specs; do printf ' %s' "${s%%=*}"; done): $OUTPUTS/panel_$SUFFIX/panel.md" \
    || say "the comparison table failed: see $LOGS/sepfull_panel.log"
fi
if [ -z "$failed" ]; then say "SEPFULL_DONE"; else say "SEPFULL_INCOMPLETE: failed:$failed. Start the script again to retry them; finished systems are skipped."; fi
