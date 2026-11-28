#!/bin/bash
# Fresh 24-game evals of two checkpoints vs the passive (0) and unfair (4) bots, to pick a policy without eval-draw luck.
# Usage (inside WSL): bash scripts/eval_pair.sh <name_a> <ckpt_a> <name_b> <ckpt_b>   -> runs/evalx_<name>_<passive|unfair>
cd /mnt/c/Users/ADMIN/Documents/GitHub/dotasim || exit 1
export PATH="$HOME/dotasim-venv/bin:$PATH" PYTHONPATH="$PWD"
LOG=runs/overnight.log
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$LOG"; }
for pair in "$1 $2" "$3 $4"; do
  set -- $pair; name=$1; ck=$2
  for d in 0 4; do
    [ $d = 0 ] && tag=passive || tag=unfair
    say "=== evalx $name vs $tag: $ck"
    python -m dotasim.eval.eval --checkpoint "$ck" --games 24 --instances 8 --difficulty $d --cap 300 --out "runs/evalx_${name}_${tag}" > "runs/evalx_${name}_${tag}.log" 2>&1
    pkill -9 dota2; sleep 8
    say "evalx $name vs $tag: $(python -c "import json,statistics;g=json.load(open('runs/evalx_${name}_${tag}/eval.json'))['games'];l=sorted(x['last_hits'] for x in g);print('median',statistics.median(l),'games',l,'deaths',sum(x['deaths'] for x in g),'denies median',statistics.median(x['denies'] for x in g))")"
  done
done
say "=== evalx done"
