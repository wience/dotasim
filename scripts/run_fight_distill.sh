#!/bin/bash
# Distill + pilot step runner (2026-12-01). STEP=collect2|train; logs to runs/fight_distill/run.log
cd /mnt/c/Users/ADMIN/Documents/GitHub/dotasim || exit 1
export PATH="$HOME/dotasim-venv/bin:$PATH" PYTHONPATH="$PWD"
LOG=runs/fight_distill/run.log
bash scripts/killservers.sh > /dev/null 2>&1; pkill -9 dota2; sleep 5
echo "=== $(date +%H:%M:%S) collect c2" | tee -a "$LOG"
python scripts/fight_distill.py collect runs/st2_deny2/policy.pt runs/fight_distill/c2.npz 600 2>&1 | grep -E 'Traceback|Error|decisions|results_|wins_|losses' | tee -a "$LOG"
pkill -9 dota2; sleep 5
echo "=== $(date +%H:%M:%S) train" | tee -a "$LOG"
python scripts/fight_distill.py train runs/st2_deny2/policy.pt runs/fight_distill/c1.npz,runs/fight_distill/c2.npz runs/fight_distill/policy.pt 400 2>&1 | grep -E 'Traceback|Error|step|wrote' | tee -a "$LOG"
echo "=== $(date +%H:%M:%S) done" | tee -a "$LOG"
