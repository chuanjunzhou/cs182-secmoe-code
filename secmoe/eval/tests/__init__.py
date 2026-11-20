"""Tests of the evaluation harness.

On the WSL box the scripts under test start scripts/keep_busy.sh (see secmoe/eval/stage_proc.py). Tests must not start
real background loops, so the switch is off for everything this package runs, in this process and in the scripts and
chains it starts. A test that wants the real behaviour sets KEEP_BUSY itself.
"""
import os

os.environ.setdefault("KEEP_BUSY", "0")
