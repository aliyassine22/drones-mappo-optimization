#!/usr/bin/env bash
# EXP-015 test_fast evaluations at commit E, in the worktree, DRONE_EVAL_LEDGER unset.
cd "C:/Users/User/Desktop/rl-drones/.claude/worktrees/project-status-overview-cf1dfe" || exit 1
unset DRONE_EVAL_LEDGER
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
V="C:/Users/User/Desktop/rl-drones/.venv/Scripts/python.exe"
LOG="$1"
E=f2566c3
[ "$(git rev-parse --short=7 HEAD)" = "$E" ] || { echo "HEAD is not E"; exit 1; }
status(){ echo "[git status] $(git status --short | tr '\n' ';')" >> "$LOG"; }
for rung in "4 48" "5 54" "6 60"; do
  set -- $rung; n=$1; L=$2; d=runs/exp012/n${n}_s${L}
  status; echo "== scripted $n/$L $(date -u +%T)" >> "$LOG"
  "$V" -m eval.scripted_eval --split test_fast --policies b1_sweep b2_greedy b2_radio_greedy b3_lookahead_rt --drones $n --size $L --out $d/scripted >> "$LOG" 2>&1 || echo "FAILED scripted $n/$L" >> "$LOG"
done
for rung in "4 48" "5 54" "6 60"; do
  set -- $rung; n=$1; L=$2; d=runs/exp012/n${n}_s${L}
  for label in g1t_sf_ft b4_sf g1t_sf; do for s in 0 1 2 3; do for a in sampled mode; do
    out=$d/$label/seed$s/eval_test_fast_$a.npz
    if [ -f "$out" ]; then echo "skip $out (exists)" >> "$LOG"; continue; fi
    status; echo "== $label $n/$L seed$s $a $(date -u +%T)" >> "$LOG"
    "$V" -m eval.rl_eval $d/$label/seed$s --split test_fast --actions $a --drones $n --size $L >> "$LOG" 2>&1 || echo "FAILED $label $n/$L seed$s $a" >> "$LOG"
  done; done; done
done
echo "ALL DONE $(date -u +%T)" >> "$LOG"
