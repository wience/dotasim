#!/bin/bash
# Night 2026-11-05, three asks in one chain on the idle fleet:
#   st1_abl   lambda-alone ablation: bc_v4, --lam 0.995, integer level (DOTASIM_XP_LEVEL=0), 12 iterations, watchdog (does lambda suffice without the fractional level?)
#   st2_dn    denies: st2_d4b + 60 vs the unfair bot with DOTASIM_W_DN=0.15 (3x), watchdog (do denies appear when the weight matches last hits?)
#   st3_a     stage 3: self-play from st2_d4b, 20% waves vs the unfair bot, 20% vs pool checkpoints, 10-minute games, evals kept at 300 s; then st3_b + 60 if it holds
# lambda 0.995 throughout. Stop cleanly between stages: touch runs/STOP_CHAIN.
# Run inside WSL: wsl.exe -d Ubuntu -- bash /mnt/c/Users/ADMIN/Documents/GitHub/dotasim/scripts/run_night_1105.sh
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
export DOTASIM_XP_LEVEL=0
stage st1_abl runs/bc_v4/policy.pt --p-valve 1 --p-pool 0 --difficulty 0 --cap 300 --iterations 12
unset DOTASIM_XP_LEVEL
[ -f runs/STOP_CHAIN ] && { say "STOP_CHAIN"; exit 0; }
export DOTASIM_W_DN=0.15
stage st2_dn runs/st2_d4b/policy.pt --p-valve 1 --p-pool 0 --difficulty 4 --cap 300 --iterations 60
unset DOTASIM_W_DN
[ -f runs/STOP_CHAIN ] && { say "STOP_CHAIN"; exit 0; }
stage st3_a runs/st2_d4b/policy.pt --p-valve 0.2 --p-pool 0.2 --difficulty 4 --cap 600 --eval-cap 300 --iterations 60
[ -f runs/STOP_CHAIN ] && { say "STOP_CHAIN"; exit 0; }
[ "$STATUS" = ok ] && stage st3_b runs/st3_a/policy.pt --p-valve 0.2 --p-pool 0.2 --difficulty 4 --cap 600 --eval-cap 300 --iterations 60
say "=== night 1105 chain done"
