#!/bin/bash
# Flee distill (2026-12-02): every 10-min loss read was our hero razed down at low hp; the flee=0.5 rule (walk to the
# fountain under 50% hp until 80%) cut losses 9/48 -> 1/48 with no last-hit cost. Collect 16 games of it over st2_deny2,
# distill (CE on flee decisions + KL elsewhere), then 6 x 8-game probes of the student, unforced.
# Run inside WSL: wsl.exe -d Ubuntu -- bash /mnt/c/Users/ADMIN/Documents/GitHub/dotasim/scripts/run_flee_distill.sh
cd /mnt/c/Users/ADMIN/Documents/GitHub/dotasim || exit 1
export PATH="$HOME/dotasim-venv/bin:$PATH" PYTHONPATH="$PWD" TEACHER="${TEACHER:-flee=0.5}"
D=${D:-runs/flee_distill}; mkdir -p $D; LOG=$D/run.log
bash scripts/killservers.sh > /dev/null 2>&1; pkill -9 dota2; sleep 5
for k in 1 2; do
  echo "=== $(date +%H:%M:%S) collect f$k" | tee -a $LOG
  python scripts/fight_distill.py collect runs/st2_deny2/policy.pt $D/f$k.npz 600 2>&1 | grep -E 'Traceback|Error|decisions' | tee -a $LOG
  pkill -9 dota2; sleep 10
done
echo "=== $(date +%H:%M:%S) train" | tee -a $LOG
python scripts/fight_distill.py train runs/st2_deny2/policy.pt $D/f1.npz,$D/f2.npz $D/policy.pt 1000 2>&1 | grep -E 'Traceback|Error|step (0|500|1000):|final|wrote' | tee -a $LOG
[ -f $D/policy.pt ] && OUT=$D/wl.log CAP=600 CK=$D/policy.pt MODES="rep=1 rep=2 rep=3 rep=4 rep=5 rep=6" bash scripts/run_lh_oracle.sh > /dev/null 2>&1
echo "=== $(date +%H:%M:%S) flee distill done" | tee -a $LOG
