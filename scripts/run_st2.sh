#!/bin/bash
# Stage 2 (2026-11-04): harder Valve opponents from the stage-1 policy. st2_d2 = st1_v8d + 60 at difficulty 2 (medium),
# st2_d3 = st2_d2 + 60 at difficulty 3 (hard), st2_d4 = st2_d3 + 60 at difficulty 4 (unfair); lambda 0.995, watchdog on each.
# Stop cleanly between stages: touch runs/STOP_CHAIN. Evals stay vs passive and unfair, so the numbers compare with stage 1.
# Run inside WSL: wsl.exe -d Ubuntu -- bash /mnt/c/Users/ADMIN/Documents/GitHub/dotasim/scripts/run_st2.sh
cd /mnt/c/Users/ADMIN/Documents/GitHub/dotasim || exit 1
export PATH="$HOME/dotasim-venv/bin:$PATH" PYTHONPATH="$PWD"
LOG=runs/overnight.log
COMMON="--instances 8 --p-valve 1 --p-pool 0 --cap 300 --iterations 60 --eval-every 10 --eval-games 12 --device cuda --learner-python /home/wince/dotasim-rocm-venv/bin/python --lam 0.995"

say() { echo "$(date +%H:%M:%S) $*" | tee -a "$LOG"; }

collapsed() {   # collapsed <run>: iteration >= 8 and the last four waves averaged under 1 last hit
  python -c "
import json,sys
r=[json.loads(l) for l in open('runs/$1/log.jsonl') if l.strip()]
sys.exit(0 if len(r)>=8 and sum(x['mean_last_hits'] for x in r[-4:])/4<1.0 else 1)" 2>/dev/null
}


stage() {   # stage <name> <init checkpoint> [extra selfplay args]; sets STATUS=ok|collapsed
  local name=$1 init=$2; shift 2
  say "=== $name start: init $init $COMMON $*"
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
stage st2_d2 runs/st1_v8d/policy.pt --difficulty 2
[ -f runs/STOP_CHAIN ] && { say "STOP_CHAIN"; exit 0; }
[ "$STATUS" = ok ] && stage st2_d3 runs/st2_d2/policy.pt --difficulty 3
[ -f runs/STOP_CHAIN ] && { say "STOP_CHAIN"; exit 0; }
[ "$STATUS" = ok ] && stage st2_d4 runs/st2_d3/policy.pt --difficulty 4
say "=== stage 2 chain done"
