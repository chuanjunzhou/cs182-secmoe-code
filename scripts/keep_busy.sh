#!/bin/bash
# Keep the WSL VM from looking idle while a long run lives. (The first line names bash directly, not through env:
# the kernel then calls the process keep_busy.sh, which is how the two loops recognise each other.)
#
#   setsid -f scripts/keep_busy.sh PID < /dev/null > /dev/null 2>&1     # PID: the run to protect (a chain's lock pid)
#   KEEP_BUSY_DIR=logs scripts/keep_busy.sh --status                    # which loops are alive
#
# Why. WSL drops the Linux page cache once the VM has been idle for two minutes: its init samples /proc/stat every
# 10 s and writes 3 to /proc/sys/vm/drop_caches when 0.5% or less of all CPU time was used over twelve samples
# (microsoft/WSL, src/linux/init/util.cpp, RunMemoryReduction). On this box that write panicked the kernel twice on
# 2026-11-15 (kernel-panic-*.txt in the Windows crash folder: drop_caches_sysctl_handler, then find_lock_entries or
# __remove_mapping), and a panic ends the VM. A chain is idle that long only in its long pause after failed starts,
# which is exactly when memory on this box is in a bad state.
#
# What. A loop that spins for 2 s in every 8, about 1.6% of 16 CPUs: three times the threshold. Two loops run as a
# pair, "a" and "b", and each restarts the other when it is gone, because the faults that fail the starts also kill
# long-running shells: the first single loop died of a fatal signal 6 three minutes after it started. Starting one
# brings up both. They end by themselves when PID is gone. Starting it again while a pair runs changes nothing.
#
# The pid files are KEEP_BUSY_DIR/keep_busy_{a,b}.pid (default: logs/ next to scripts/).
self="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
dir=${KEEP_BUSY_DIR:-$(dirname "$self")/../logs}
SPIN=${KEEP_BUSY_SPIN:-2}    # seconds of spinning ...
REST=${KEEP_BUSY_REST:-6}    # ... then seconds of rest

alive() {  # alive NAME: its pid file names a live keep_busy loop (the name check guards against a reused pid)
  local p comm
  read -r p 2> /dev/null < "$dir/keep_busy_$1.pid" || return 1
  [ -n "$p" ] && [ -r "/proc/$p/comm" ] || return 1
  read -r comm 2> /dev/null < "/proc/$p/comm" || return 1
  [ "${comm#keep_busy}" != "$comm" ] && [ "$p" != "$$" ]
}

if [ "${1:-}" = "--status" ]; then
  for n in a b; do
    if alive "$n"; then echo "keep_busy $n: alive ($(cat "$dir/keep_busy_$n.pid"))"; else echo "keep_busy $n: not running"; fi
  done
  exit 0
fi

# Only WSL has the idle drop: anywhere else this does nothing (KEEP_BUSY_ANYWHERE=1 runs the loops anyway, to try them).
grep -qi microsoft /proc/sys/kernel/osrelease 2> /dev/null || [ "${KEEP_BUSY_ANYWHERE:-0}" = 1 ] || exit 0
target=${1:?the pid of the run to protect}
me=${2:-a}
other=b; [ "$me" = b ] && other=a
kill -0 "$target" 2> /dev/null || exit 0
alive "$me" && exit 0                                   # this half of the pair already runs
prlimit --pid $$ --core=1:1 2> /dev/null || ulimit -c 0  # a crash of this loop must not go to WSL's crash capture
mkdir -p "$dir" && echo $$ > "$dir/keep_busy_$me.pid"

while kill -0 "$target" 2> /dev/null; do
  end=$((SECONDS + SPIN)); while [ $SECONDS -lt $end ]; do :; done
  alive "$other" || setsid -f "$self" "$target" "$other" < /dev/null > /dev/null 2>&1
  sleep "$REST"
done
read -r p 2> /dev/null < "$dir/keep_busy_$me.pid" && [ "$p" = "$$" ] && rm -f "$dir/keep_busy_$me.pid"
exit 0
