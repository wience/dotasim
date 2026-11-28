#!/bin/bash
# Night 2026-11-29: denies. Unit feature 18 is now 'deniable'; runs/dn_init = st2_hold2 with feature 15's weights copied
# into 18 (scripts/deny_init.py); runs/dn_distill = dn_init taught to attack deniable creeps (scripts/deny_distill.py:
# 0.125 -> 7.4 denies a game unforced, last hits 19.1 -> 17.1 on 8 games).
# 0) 24-game evals of dn_distill and dn_init (the last-hit cost, measured);
# 1) st2_deny = dn_distill + 60 vs unfair, deny weight 0.15 (compare st2_hold / st2_dn2): does PPO keep the denies?
# 2) st2_deny2 = +60; 3) st3_d = self-play from st2_deny2, 60 (deny weight back to default).
# Stop cleanly between stages: touch runs/STOP_CHAIN and leave it there until the chain has exited.
# Run inside WSL: wsl.exe -d Ubuntu -- bash /mnt/c/Users/ADMIN/Documents/GitHub/dotasim/scripts/run_night_1129.sh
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
  say "=== $name end ($STATUS): $(tail -n 1 "runs/$name/log.jsonl" 2>/dev/null | grep -o '"mean_last_hits": [0-9.]*\|"mean_denies": [0-9.]*' | tr '\n' ' ')"
  touch "runs/$name/DONE"
  pkill -9 dota2; sleep 10
}

rm -f runs/STOP_CHAIN
bash scripts/killservers.sh > /dev/null 2>&1; pkill -9 dota2; sleep 5
bash scripts/eval_pair.sh dn_distill runs/dn_distill/policy.pt dn_init runs/dn_init/policy.pt
[ -f runs/STOP_CHAIN ] && { say "STOP_CHAIN"; exit 0; }
export DOTASIM_W_DN=0.15
stage st2_deny runs/dn_distill/policy.pt --p-valve 1 --p-pool 0 --difficulty 4 --cap 300 --iterations 60
[ -f runs/STOP_CHAIN ] && { say "STOP_CHAIN"; exit 0; }
[ "$STATUS" = ok ] && stage st2_deny2 runs/st2_deny/policy.pt --p-valve 1 --p-pool 0 --difficulty 4 --cap 300 --iterations 60
unset DOTASIM_W_DN
[ -f runs/STOP_CHAIN ] && { say "STOP_CHAIN"; exit 0; }
[ "$STATUS" = ok ] && stage st3_d runs/st2_deny2/policy.pt --p-valve 0.2 --p-pool 0.2 --difficulty 4 --cap 600 --eval-cap 300 --iterations 60
say "=== night 1129 chain done"
