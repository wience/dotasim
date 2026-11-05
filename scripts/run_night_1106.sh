#!/bin/bash
# Night 2026-11-06: attack hold in the Lua (a move no longer cancels a swing before it lands). st2_hold = st2_d4b + 60 vs unfair with
# the deny weight 0.15 (compare st2_dn2, same settings without the hold); st2_hold2 = +60; st3_c = self-play from st2_hold2, 60. lambda 0.995 throughout.
# Stop cleanly between stages: touch runs/STOP_CHAIN and leave it there until the chain has exited.
# Run inside WSL: wsl.exe -d Ubuntu -- bash /mnt/c/Users/ADMIN/Documents/GitHub/dotasim/scripts/run_night_1106.sh
cd /mnt/c/Users/ADMIN/Documents/GitHub/dotasim || exit 1
export PATH="$HOME/dotasim-venv/bin:$PATH" PYTHONPATH="$PWD"
LOG=runs/overnight.log
COMMON="--instances 8 --eval-every 10 --eval-games 12 --device cuda --learner-python /home/wince/dotasim-rocm-venv/bin/python --lam 0.995"

say() { echo "$(date +%H:%M:%S) $*" | tee -a "$LOG"; }

collapsed() {   # collapsed <run>: iteration >= 8 and the last four waves averaged under 1 last hit
  python -c "
import json,sys
r=[json.loads(l) for l in open('runs/$1/log.jsonl') if l.strip()]
sys.exit(0 if len(r)>=8 and sum(x['mean_last_hits'] for x in r[-4:])/4<1.0 else 1)" 2>/dev/null
}

stage() {   # stage <name> <init checkpoint> [extra selfplay args]; sets STATUS=ok|collapsed
  local name=$1 init=$2; shift 2
  say "=== $name start: init $init $COMMON $* (DOTASIM_XP_LEVEL=${DOTASIM_XP_LEVEL-1} DOTASIM_W_DN=${DOTASIM_W_DN-0.05})"
  mkdir -p "runs/$name"
  python.exe scripts/publish_status.py "runs/$name" --every 60 > "runs/$name/publish.log" 2>&1 &
  python -m dotasim.train.selfplay --init "$init" $COMMON "$@" --out "runs/$name" > "runs/$name/train.log" 2>&1 &
  local pid=$!
  STATUS=ok
  while kill -0 $pid 2>/dev/null; do
    sleep 60
    if collapsed "$name"; then
      say "$name collapsed (watchdog), stopping it"
      kill $pid; sleep 5; kill -9 $pid 2>/dev/null
      STATUS=collapsed
    fi
  done
  say "=== $name end ($STATUS): $(tail -c 400 "runs/$name/log.jsonl" 2>/dev/null | grep -o '"mean_last_hits": [0-9.]*' | tail -1)"
  touch "runs/$name/DONE"
  pkill -9 dota2; sleep 10
}

rm -f runs/STOP_CHAIN
export DOTASIM_W_DN=0.15
stage st2_hold runs/st2_d4b/policy.pt --p-valve 1 --p-pool 0 --difficulty 4 --cap 300 --iterations 60
[ -f runs/STOP_CHAIN ] && { say "STOP_CHAIN"; exit 0; }
[ "$STATUS" = ok ] && stage st2_hold2 runs/st2_hold/policy.pt --p-valve 1 --p-pool 0 --difficulty 4 --cap 300 --iterations 60
unset DOTASIM_W_DN
[ -f runs/STOP_CHAIN ] && { say "STOP_CHAIN"; exit 0; }
[ "$STATUS" = ok ] && stage st3_c runs/st2_hold2/policy.pt --p-valve 0.2 --p-pool 0.2 --difficulty 4 --cap 600 --eval-cap 300 --iterations 60
say "=== night 1106 chain done"
