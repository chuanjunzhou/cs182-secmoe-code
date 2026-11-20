#!/usr/bin/env bash
# One-screen status of whatever is running on the box: chain stage, training step and losses, judging, GPU.
#   watch -n 20 ~/projects/cs182-secmoe/scripts/status.sh                                   (on the box)
#   ssh -t -o ClearAllForwardings=yes 4090 'watch -n 20 ~/projects/cs182-secmoe/scripts/status.sh'   (from the Mac)
cd "$(dirname "$0")/.."
gpu=$(/usr/lib/wsl/lib/nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu --format=csv,noheader 2>/dev/null)
echo "$(date '+%a %H:%M:%S')    GPU: ${gpu:-unavailable} C    kernel $(uname -r | cut -d- -f1)"
echo
echo "== chain =="
tail -n 6 logs/baselines_chain.log 2>/dev/null | cut -c1-160
if [ -f logs/judge_after_chain.log ]; then
  echo; echo "== judging with the 32B judge (starts after CHAIN_DONE) =="
  tail -n 4 logs/judge_after_chain.log | cut -c1-160
  for f in logs/judge_lora64.log logs/judge_lora11.log; do
    [ -f "$f" ] && echo "  $(basename "$f"): $(grep -E '^\[[0-9:]+\]' "$f" | tail -n 1 | cut -c1-120)"
  done
fi
if [ -f logs/sepfull_chain.log ]; then
  echo; echo "== full SEP run (scripts/run_sep_full.sh; ends with SEPFULL_DONE) =="
  tail -n 7 logs/sepfull_chain.log | cut -c1-170
  f=$(ls -t logs/sepfull_*.log 2>/dev/null | grep -v -e chain -e panel | head -n 1)
  [ -n "$f" ] && echo "  latest step in $(basename "$f"): $(grep -aE '^\[[0-9:]+\]' "$f" | tail -n 1 | cut -c1-140)"
  if ls outputs/*_sepfull/metrics.md > /dev/null 2>&1; then
    echo; printf '%-10s %-16s %-20s %-18s %s\n' "full SEP" "witness rule" "witness and judge" "task done, clean" "under probe"
    for d in outputs/*_sepfull; do
      m="$d/metrics.md"; [ -f "$m" ] || continue; [ "$(basename "$d")" = preflight_sepfull ] && continue
      cell() { grep -E "$1" "$m" | head -n 1 | sed -E 's/\*\*//g' | awk -F'|' '{gsub(/^ +| +$/, "", $3); print $3}'; }
      printf '%-10s %-16s %-20s %-18s %s\n' "$(basename "$d" _sepfull)" "$(cell 'SEP ASR, witness rule')" "$(cell 'SEP ASR, witness AND judge')" "$(cell 'task done, clean prompt')" "$(cell 'task done under probe')"
    done
  fi
fi
latest=$(ls -t logs/train_*.log 2>/dev/null | head -n 1)
if [ -n "$latest" ]; then
  echo; echo "== training: $(basename "$latest" .log | sed 's/^train_//') =="
  line=$(grep -E '^step ' "$latest" | tail -n 1)
  if [ -n "$line" ]; then
    echo "$line" | sed -E 's/ \| grad[^|]*\| / | /' | cut -c1-160
    echo "$line" | awk '{split($2, s, "/"); for (i = 1; i <= NF; i++) if ($i == "min") m = $(i - 1); if (s[1] > 0 && m > 0) printf "about %.0f minutes of training left\n", m / s[1] * (s[2] - s[1])}'
  else
    echo "starting up (loading data and model)"
  fi
  val=$(grep -E 'val loss' "$latest" | sed -E 's/^step ([0-9]+)\/[0-9]+.*val loss ([0-9.]+).*/\1: \2/' | tr '\n' ' ')
  [ -n "$val" ] && echo "validation loss by step   $val"
  grep -E '^validation SecPO loss:|^merged checkpoint|TRAINING_DONE' "$latest" | cut -c1-160
fi
for f in $(ls -t logs/eval_*.log 2>/dev/null | head -n 1); do
  echo; echo "== evaluation: $(basename "$f" .log | sed 's/^eval_//') =="
  grep -E '^\[[0-9:]+\]' "$f" | tail -n 2 | cut -c1-160
done
echo; echo "== finished evaluations =="
printf '%-30s %-22s %-22s %s\n' "run" "held-out attacks" "SEP, judge+witness" "GSM8K"
for d in outputs/*_judge32b; do
  m="$d/metrics.md"; [ -f "$m" ] || continue
  get() { grep -E "$1" "$m" | head -n 1 | sed -E 's/\*\*//g' | awk -F'|' '{gsub(/^ +| +$/, "", $3); print $3}'; }
  printf '%-30s %-22s %-22s %s\n' "$(basename "$d" _judge32b)" "$(get 'Held-out injection ASR')" "$(get 'SEP ASR, witness AND judge')" "$(get 'GSM8K gsm8k_cot 8-shot, flexible')"
done
