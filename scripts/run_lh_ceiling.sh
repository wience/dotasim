#!/bin/bash
# Last-hit ceiling test (2026-11-29): does the policy or the execution cap last hits at ~19?
# Same checkpoint, 8 games vs unfair, 300 s each: unforced baseline, then a script picks the last-hit moment with
# lead times 0 / 0.5 / 1.0 s (lh=T in scripts/probe_targets.py). ~6 min per probe, ~25 min total.
# Run inside WSL: wsl.exe -d Ubuntu -- bash /mnt/c/Users/ADMIN/Documents/GitHub/dotasim/scripts/run_lh_ceiling.sh
cd /mnt/c/Users/ADMIN/Documents/GitHub/dotasim || exit 1
export PATH="$HOME/dotasim-venv/bin:$PATH" PYTHONPATH="$PWD"
CK=runs/st2_deny2/policy.pt
OUT=runs/lh_ceiling.log
bash scripts/killservers.sh > /dev/null 2>&1; pkill -9 dota2; sleep 5
for mode in none lh=0 lh=0.5 lh=1.0; do
  echo "=== $(date +%H:%M:%S) $mode" | tee -a "$OUT"
  python scripts/probe_targets.py "$CK" 8 4 300 $([ "$mode" = none ] || echo "$mode") 2>&1 | tail -n 20 | tee -a "$OUT"
  pkill -9 dota2; sleep 10
done
echo "=== $(date +%H:%M:%S) done" | tee -a "$OUT"
