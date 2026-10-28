#!/bin/bash
# Overnight 2026-10-29: stage-1 runs in sequence, one fleet at a time (8 servers saturate the box). Log: runs/overnight.log
#   st1_v2b  control: st1_v2 continued unchanged for 60 iterations
#   st1_v3   optimizer: same init, lr 3e-4 and 4 epochs (st1_v2 ran at approx_kl 0.003, clipfrac 0.04: the trust region never bound)
#   bc_v4 + gate + st1_v4   timing features (git stash), retrained clone, then stage 1 from it with st1_v2's settings
# Run inside WSL: wsl.exe -d Ubuntu -- bash /mnt/c/Users/ADMIN/Documents/GitHub/dotasim/scripts/overnight_1029.sh
cd /mnt/c/Users/ADMIN/Documents/GitHub/dotasim || exit 1
export PATH="$HOME/dotasim-venv/bin:$PATH" PYTHONPATH="$PWD"
LOG=runs/overnight.log
COMMON="--instances 8 --p-valve 1 --p-pool 0 --difficulty 0 --cap 300 --iterations 60 --eval-every 10 --eval-games 12 --device cuda --learner-python /home/wince/dotasim-rocm-venv/bin/python"
GIT=git; command -v git.exe >/dev/null && GIT=git.exe   # the stash was made by Windows git

say() { echo "$(date +%H:%M:%S) $*" | tee -a "$LOG"; }

stage() {   # stage <name> <init checkpoint> [extra selfplay args]
  local name=$1 init=$2; shift 2
  say "=== $name start: init $init $*"
  mkdir -p "runs/$name"
  python.exe scripts/publish_status.py "runs/$name" --every 60 > "runs/$name/publish.log" 2>&1 &   # Windows python holds the GitHub credentials
  python -m dotasim.train.selfplay --init "$init" $COMMON "$@" --out "runs/$name" > "runs/$name/train.log" 2>&1
  say "=== $name exit $? : $(tail -c 400 "runs/$name/log.jsonl" 2>/dev/null | grep -o '"mean_last_hits": [0-9.]*' | tail -1)"
  touch "runs/$name/DONE"   # the publisher pushes once more and exits
  pkill -9 dota2; sleep 10
}

stage st1_v2b runs/st1_v2/policy.pt
stage st1_v3 runs/st1_v2/policy.pt --lr 3e-4 --epochs 4

if $GIT stash pop; then
  say "stash popped: timing features (UNIT_DIM 19, HERO_DIM 25, cache v4)"
  if python -m pytest -q tests/test_features_golden.py >> "$LOG" 2>&1; then
    mkdir -p runs/bc_v4
    python -m dotasim.train.bc --data data/sf_mirror_v1 --epochs 8 --batch 16 --out runs/bc_v4 > runs/bc_v4/train.log 2>&1
    say "bc_v4 exit $? : $(head -c 300 runs/bc_v4/result.json 2>/dev/null)"
    python -m dotasim.eval.eval --checkpoint runs/bc_v4/policy.pt --games 12 --instances 6 --difficulty 0 --cap 300 --out runs/eval_bc_v4_passive > runs/eval_bc_v4_passive.log 2>&1
    say "bc_v4 gate (median last hits per side, Radiant 2 / Dire 3): $(python -c "import json,statistics as s;g=json.load(open('runs/eval_bc_v4_passive/eval.json'))['games'];print({t:s.median([x['last_hits'] for x in g if x['side']==t]) for t in (2,3)})")"
    pkill -9 dota2; sleep 10
    stage st1_v4 runs/bc_v4/policy.pt
  else
    say "features golden test failed; v4 code left in the working tree, bc_v4 and st1_v4 skipped"
  fi
else
  say "stash pop failed; bc_v4 and st1_v4 skipped"
fi
say "=== overnight done"
