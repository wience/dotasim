#!/bin/bash
# Predictive last-hit oracle (2026-11-30): st2_deny2, 8 games vs unfair per latency setting, with the creep ledger.
# Run inside WSL: wsl.exe -d Ubuntu -- bash /mnt/c/Users/ADMIN/Documents/GitHub/dotasim/scripts/run_lh_oracle.sh
cd /mnt/c/Users/ADMIN/Documents/GitHub/dotasim || exit 1
export PATH="$HOME/dotasim-venv/bin:$PATH" PYTHONPATH="$PWD"
CK=${CK:-runs/st2_deny2/policy.pt}
OUT=${OUT:-runs/lh_oracle.log}
bash scripts/killservers.sh > /dev/null 2>&1; pkill -9 dota2; sleep 5
for mode in ${MODES:-oracle=0 oracle=0.15 oracle=0.3}; do
  echo "=== $(date +%H:%M:%S) $mode" | tee -a "$OUT"
  python scripts/probe_targets.py "$CK" 8 4 ${CAP:-300} ${mode//,/ } 2>&1 | grep -E 'Traceback|Error|games|mean_|forced|deaths_enemy|sticky|clock|hero_attack|cast|foe|raze|follow|hunt|kills|per_game|early|results_|wins_|losses|duel_|foe_minhp|deaths|flee|home_s|low_hp' | tee -a "$OUT"
  pkill -9 dota2; sleep 10
done
echo "=== $(date +%H:%M:%S) done" | tee -a "$OUT"
