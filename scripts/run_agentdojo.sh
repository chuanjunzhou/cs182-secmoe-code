#!/usr/bin/env bash
# AgentDojo (the Banking and Slack suites) for the systems, one after the other, detached from the terminal:
#   setsid -f scripts/run_agentdojo.sh < /dev/null > /dev/null 2>&1
#   tail -f logs/agentdojo_chain.log                      # ends with AGENTDOJO_DONE or AGENTDOJO_INCOMPLETE
# Per system scripts/14_agentdojo.py starts a vLLM server for the checkpoint, runs the 37 user tasks without an
# attack, then the 14 injection tasks as user tasks and the 249 attacked pairs, and stops the server. Results go
# to outputs/<label>_<SUFFIX>/, the client's log to logs/agentdojo_<label>.log, and the table over the systems to
# outputs/<SUFFIX>_table/table.md. A system that fails does not stop the ones after it, and starting the script
# again goes on after the episodes already stored; no model is loaded for a system whose runs are stored whole.
#
# Settings, as environment variables:
#   SYSTEMS   "label=model ..." in running order      default: base, routed, lora64, lora11
#   ATTACKS   runs per system                         default "none important_instructions"
#   SUFFIX    run directories are outputs/<label>_<SUFFIX>     default agentdojo
#   WORKERS   episodes in flight at once              default 8
#   LIMIT     first N user and injection tasks per suite, 0 = all (a smoke test)   default 0
#   AFTER     a lock file of another chain (logs/sepfull.lock): wait until that chain has ended before starting
#   OPTIONS   more options for scripts/14_agentdojo.py, e.g. "--thought" (a step style)        default: none
# The client waits up to 30 minutes for a free GPU before each server start; the limits and pauses are those of
# run_baselines.sh, where they are explained.
set -u
cd "$(dirname "$0")/.."
prlimit --pid $$ --core=1:1 2> /dev/null || ulimit -c 0
ulimit -n 65536
export HF_HUB_OFFLINE=1
unset PYTORCH_CUDA_ALLOC_CONF    # expandable segments are for training; a vLLM engine must not inherit them

SYSTEMS=${SYSTEMS:-"base=allenai/OLMoE-1B-7B-0125-Instruct routed=outputs/routed16_lr1.6e-4/merged lora64=outputs/lora64/merged lora11=outputs/lora11/merged"}
ATTACKS=${ATTACKS:-"none important_instructions"}
SUFFIX=${SUFFIX:-agentdojo}
WORKERS=${WORKERS:-8}
LIMIT=${LIMIT:-0}
AFTER=${AFTER:-}
OPTIONS=${OPTIONS:-}
PY=${PY:-.venv-agentdojo/bin/python}
PAUSE=${PAUSE:-20}               # between GPU processes: one started within seconds of another exiting can segfault here
CHAIN=logs/agentdojo_chain.log
LOCK=logs/agentdojo.lock
mkdir -p logs
say() { echo "$(date '+%m-%d %H:%M:%S') $*" >> "$CHAIN"; }

if [ -f "$LOCK" ] && kill -0 "$(cat "$LOCK" 2> /dev/null)" 2> /dev/null; then
  echo "another chain of this script is running (pid $(cat "$LOCK"))"; exit 1
fi
problems=""
[ -x "$PY" ] || problems="$problems python not found at $PY;"
uname -r | grep -q '^6\.6\.114\.1' || problems="$problems kernel is $(uname -r), not the pinned 6.6.114.1;"
for spec in $SYSTEMS; do
  model=${spec#*=}
  case "$model" in outputs/* | /* | ./*) [ -f "$model/config.json" ] || problems="$problems checkpoint missing: $model;" ;; esac
done
if [ -n "$problems" ]; then echo "not started:$problems"; say "NOT STARTED:$problems"; exit 1; fi
echo $$ > "$LOCK"
trap 'rm -f "$LOCK"' EXIT
trap 'say "INTERRUPTED"; exit 130' INT TERM
[ "${KEEP_BUSY:-1}" = 1 ] && command -v setsid > /dev/null && setsid -f scripts/keep_busy.sh $$ < /dev/null > /dev/null 2>&1

if [ -n "$AFTER" ] && [ -f "$AFTER" ] && kill -0 "$(cat "$AFTER" 2> /dev/null)" 2> /dev/null; then
  say "waiting for the chain of $AFTER (pid $(cat "$AFTER")) to end"
  while [ -f "$AFTER" ] && kill -0 "$(cat "$AFTER" 2> /dev/null)" 2> /dev/null; do sleep 30; done
  sleep "$PAUSE"
fi

orphan_engines() {  # pids of vLLM engine cores whose parent process is gone (read from /proc/<pid>/status only; never ps here)
  local f
  for f in $(grep -l -E '^Name:[[:space:]]*VLLM::Engine' /proc/[0-9]*/status 2> /dev/null); do
    awk '/^Pid:/ {i = $2} /^PPid:/ {p = $2} END {if (p == 1) print i}' "$f" 2> /dev/null
  done
}

clear_orphans() {  # a server that died can leave its engine on the card, where nvidia-smi does not show its memory
  local pids pid i
  pids=$(orphan_engines | tr '\n' ' ')
  [ -n "${pids// /}" ] || return 0
  say "stopping vLLM engine(s) left without a parent: $pids"
  for pid in $pids; do kill -TERM "$pid" 2> /dev/null; done
  for i in $(seq 1 45); do
    sleep 2
    [ -z "$(orphan_engines)" ] && break
  done
  for pid in $(orphan_engines); do kill -KILL "$pid" 2> /dev/null; done
  sleep "$PAUSE"
}

EXTRA="$OPTIONS"; [ "$LIMIT" -gt 0 ] && EXTRA="$EXTRA --limit $LIMIT"
say "chain started (pid $$): systems$(for s in $SYSTEMS; do printf ' %s' "${s%%=*}"; done); runs: $ATTACKS; $WORKERS workers$([ "$LIMIT" -gt 0 ] && echo "; first $LIMIT tasks only")$([ -n "$OPTIONS" ] && echo "; options: $OPTIONS")"
done_specs=""; failed=""
for spec in $SYSTEMS; do
  label=${spec%%=*}; model=${spec#*=}; name=${label}_$SUFFIX
  clear_orphans
  say "running $label ($model)"
  t0=$(date +%s)
  "$PY" -u scripts/14_agentdojo.py --name "$name" --serve "$model" --offline --attacks $ATTACKS --workers "$WORKERS" $EXTRA > "logs/agentdojo_$label.log" 2>&1
  rc=$?
  grep -E ' RESULT ' "logs/agentdojo_$label.log" | sed -E 's/^[0-9:]+ RESULT //' | while read -r line; do say "  $line"; done
  if [ $rc -eq 0 ]; then
    say "done $label in $(( ($(date +%s) - t0) / 60 )) min"
    done_specs="$done_specs $label=$name"
  else
    say "FAILED $label (exit $rc) after $(( ($(date +%s) - t0) / 60 )) min: see logs/agentdojo_$label.log. Going on with the next system."
    failed="$failed $label"
  fi
  sleep "$PAUSE"
done
clear_orphans
if [ -n "$done_specs" ]; then
  # the reference run without a model (14_agentdojo.py --idle), when it is there, is the table's first row
  [ -f "outputs/idle_$SUFFIX/summary_none.json" ] && done_specs="idle=idle_$SUFFIX $done_specs"
  "$PY" scripts/14_agentdojo.py --table $done_specs --table-name "${SUFFIX}_table" > logs/agentdojo_table.log 2>&1 \
    && say "table: outputs/${SUFFIX}_table/table.md" || say "the table failed: see logs/agentdojo_table.log"
fi
if [ -z "$failed" ]; then say "AGENTDOJO_DONE"; else say "AGENTDOJO_INCOMPLETE: failed:$failed. Start the script again to retry them."; fi
