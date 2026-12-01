#!/bin/bash
# Fight pilot (2026-12-01): 10-min W/L of the distilled duel policy, a <=20-iteration PPO pilot from it vs unfair at
# cap 600 (last-hit collapse watchdog), then the pilot's W/L. Probes are 8-game batches (no per-episode reset).
# Run inside WSL: wsl.exe -d Ubuntu -- bash /mnt/c/Users/ADMIN/Documents/GitHub/dotasim/scripts/run_fight_pilot.sh
cd /mnt/c/Users/ADMIN/Documents/GitHub/dotasim || exit 1
export PATH="$HOME/dotasim-venv/bin:$PATH" PYTHONPATH="$PWD"
INIT=${INIT:-runs/fight_distill/policy.pt}; name=${NAME:-fight_pilot}; WL=${WL:-runs/fight_distill/wl.log}
LOG=$(dirname $WL)/run.log
COMMON="--instances 8 --eval-every 10 --eval-games 12 --device cuda --learner-python /home/wince/dotasim-rocm-venv/bin/python --lam 0.995"
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$LOG"; }
probe() { OUT=$WL CAP=600 CK=$1 MODES="${REPS:-rep=1 rep=2 rep=3}" bash scripts/run_lh_oracle.sh > /dev/null 2>&1; }
collapsed() {
  python -c "
import json,sys
r=[json.loads(l) for l in open('runs/$1/log.jsonl') if l.strip()]
sys.exit(0 if len(r)>=8 and sum(x['mean_last_hits'] for x in r[-4:])/4<1.0 else 1)" 2>/dev/null
}
rm -f runs/STOP_CHAIN
[ -z "$SKIP_INIT_PROBE" ] && { say "=== probe init"; echo "### CK $INIT" >> $WL; probe $INIT; }
[ -f runs/STOP_CHAIN ] && { say "STOP_CHAIN"; exit 0; }
mkdir -p runs/$name
say "=== $name start"
python.exe scripts/publish_status.py "runs/$name" --every 60 > "runs/$name/publish.log" 2>&1 &
python -m dotasim.train.selfplay --init $INIT $COMMON --p-valve 1 --p-pool 0 --difficulty 4 --cap 600 --iterations 20 --out runs/$name > runs/$name/train.log 2>&1 &
pid=$!; STATUS=ok
while kill -0 $pid 2>/dev/null; do
  sleep 60
  if collapsed $name; then say "$name collapsed (watchdog)"; kill $pid; sleep 5; kill -9 $pid 2>/dev/null; STATUS=collapsed; fi
done
say "=== $name end ($STATUS): $(tail -n 1 runs/$name/log.jsonl 2>/dev/null | head -c 400)"
pkill -9 dota2; sleep 10
[ "$STATUS" = ok ] && { echo "### CK runs/$name/policy.pt" >> $WL; say "=== probe pilot"; probe runs/$name/policy.pt; }
say "=== fight pilot done"
