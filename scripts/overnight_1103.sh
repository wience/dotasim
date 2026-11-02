#!/bin/bash
# Overnight 2026-11-03: does RL from bc_v4 (timing features) survive, and does a value warm-up save it if not?
#   st1_v5    stage 1 from bc_v4, st1_v2's settings, with a collapse watchdog (iteration >= 8 and the last four waves under 1 last hit)
#   st1_v5w   only if st1_v5 collapsed: the same with --value-warmup 5 (first five updates train the value head only)
#   <survivor>b   the survivor continued for 60 more iterations (st1_v2 -> st1_v2b went 9 -> 11 that way)
#   if both collapse: st1_v4's iteration-5 checkpoint evaluated greedy and sampled (is hiding a sampling artefact?)
# Log: runs/overnight.log.  Run inside WSL: wsl.exe -d Ubuntu -- bash /mnt/c/Users/ADMIN/Documents/GitHub/dotasim/scripts/overnight_1103.sh
cd /mnt/c/Users/ADMIN/Documents/GitHub/dotasim || exit 1
export PATH="$HOME/dotasim-venv/bin:$PATH" PYTHONPATH="$PWD"
LOG=runs/overnight.log
COMMON="--instances 8 --p-valve 1 --p-pool 0 --difficulty 0 --cap 300 --iterations 60 --eval-every 10 --eval-games 12 --device cuda --learner-python /home/wince/dotasim-rocm-venv/bin/python"

say() { echo "$(date +%H:%M:%S) $*" | tee -a "$LOG"; }

collapsed() {   # collapsed <run>: iteration >= 8 and the last four waves averaged under 1 last hit
  python -c "
import json,sys
r=[json.loads(l) for l in open('runs/$1/log.jsonl') if l.strip()]
sys.exit(0 if len(r)>=8 and sum(x['mean_last_hits'] for x in r[-4:])/4<1.0 else 1)" 2>/dev/null
}

stage() {   # stage <name> <init checkpoint> [extra selfplay args]; sets STATUS=ok|collapsed
  local name=$1 init=$2; shift 2
  say "=== $name start: init $init $*"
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

stage st1_v5 runs/bc_v4/policy.pt
SURVIVOR=st1_v5
if [ "$STATUS" = collapsed ]; then
  stage st1_v5w runs/bc_v4/policy.pt --value-warmup 5
  SURVIVOR=st1_v5w
fi
if [ "$STATUS" = ok ]; then
  stage ${SURVIVOR}b "runs/$SURVIVOR/policy.pt"
else
  say "both collapsed; greedy vs sampled evaluation of st1_v4 iteration 5"
  python -m dotasim.eval.eval --checkpoint runs/st1_v4/pool/it0005.pt --games 12 --instances 6 --difficulty 0 --cap 300 --out runs/eval_st1v4_it5_sampled > runs/eval_st1v4_it5_sampled.log 2>&1
  pkill -9 dota2; sleep 10
  python -m dotasim.eval.eval --checkpoint runs/st1_v4/pool/it0005.pt --games 12 --instances 6 --difficulty 0 --cap 300 --greedy --out runs/eval_st1v4_it5_greedy > runs/eval_st1v4_it5_greedy.log 2>&1
  pkill -9 dota2
  for m in sampled greedy; do say "st1_v4 it5 $m: $(python -c "import json;g=json.load(open('runs/eval_st1v4_it5_$m/eval.json'))['games'];print(sorted(x['last_hits'] for x in g))")"; done
fi
say "=== overnight done"
