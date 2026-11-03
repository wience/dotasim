#!/bin/bash
# After the v3 control (st1_v2c): fractional-level shaping from bc_v4.
#   st1_v7    bc_v4, st1_v2's settings, fractional level (reward.py xp_level), collapse watchdog
#   st1_v7b   only if st1_v7 survived 60 iterations: 60 more
#   if st1_v7 collapsed: st1_v7lr  bc_v4, integer level (DOTASIM_XP_LEVEL=0), lr 3e-5 (does slowing the drift help at all?)
#                        st1_v2d   st1_v2b continued 60 iterations under the v3 worktree (stock reward) so the night ends with a number
# Log: runs/overnight.log.  Run inside WSL: wsl.exe -d Ubuntu -- bash /mnt/c/Users/ADMIN/Documents/GitHub/dotasim/scripts/run_after_v2c.sh
MAIN=/mnt/c/Users/ADMIN/Documents/GitHub/dotasim
V3=/mnt/c/Users/ADMIN/Documents/GitHub/dotasim-v3
export PATH="$HOME/dotasim-venv/bin:$PATH"
LOG=$MAIN/runs/overnight.log
COMMON="--instances 8 --p-valve 1 --p-pool 0 --difficulty 0 --cap 300 --iterations 60 --eval-every 10 --eval-games 12 --device cuda --learner-python /home/wince/dotasim-rocm-venv/bin/python"

say() { echo "$(date +%H:%M:%S) $*" | tee -a "$LOG"; }

collapsed() {   # collapsed <run>: iteration >= 8 and the last four waves averaged under 1 last hit
  python -c "
import json,sys
r=[json.loads(l) for l in open('$MAIN/runs/$1/log.jsonl') if l.strip()]
sys.exit(0 if len(r)>=8 and sum(x['mean_last_hits'] for x in r[-4:])/4<1.0 else 1)" 2>/dev/null
}

stage() {   # stage <name> <init checkpoint> <code dir> [extra selfplay args]; sets STATUS=ok|collapsed
  local name=$1 init=$2 code=$3; shift 3
  say "=== $name start: init $init code $code $* (DOTASIM_XP_LEVEL=${DOTASIM_XP_LEVEL-1})"
  mkdir -p "$MAIN/runs/$name"
  (cd "$MAIN" && python.exe scripts/publish_status.py "runs/$name" --every 60 > "runs/$name/publish.log" 2>&1) &
  (cd "$code" && PYTHONPATH=$code python -m dotasim.train.selfplay --init "$init" $COMMON "$@" --out "$MAIN/runs/$name" > "$MAIN/runs/$name/train.log" 2>&1) &
  local pid=$!
  STATUS=ok
  while kill -0 $pid 2>/dev/null; do
    sleep 60
    if collapsed "$name"; then
      say "$name collapsed (watchdog), stopping it"
      pkill -f "dotasim.train.selfplay.*runs/$name"; sleep 5; pkill -9 -f "dotasim.train.selfplay.*runs/$name" 2>/dev/null
      STATUS=collapsed
    fi
  done
  say "=== $name end ($STATUS): $(tail -c 400 "$MAIN/runs/$name/log.jsonl" 2>/dev/null | grep -o '"mean_last_hits": [0-9.]*' | tail -1)"
  touch "$MAIN/runs/$name/DONE"
  pkill -9 dota2; sleep 10
}

while [ ! -f "$MAIN/runs/st1_v2c/DONE" ]; do sleep 60; done
sleep 30; pkill -9 dota2; sleep 5
stage st1_v7 "$MAIN/runs/bc_v4/policy.pt" "$MAIN"
if [ "$STATUS" = ok ]; then
  stage st1_v7b "$MAIN/runs/st1_v7/policy.pt" "$MAIN"
else
  export DOTASIM_XP_LEVEL=0
  stage st1_v7lr "$MAIN/runs/bc_v4/policy.pt" "$MAIN" --lr 3e-5
  unset DOTASIM_XP_LEVEL
  stage st1_v2d "$MAIN/runs/st1_v2b/policy.pt" "$V3"
fi
say "=== after-v2c chain done"
