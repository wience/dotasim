#!/bin/bash
# st1_v2c: the v3 control replicate. Stage 1 from bc_v3 with the v3 feature code (worktree ../dotasim-v3 at dd5e662),
# st1_v2's exact settings, collapse watchdog on. Is RL from a clone 1-of-1 lucky on v3, or does v4 collapse specifically?
# Run inside WSL: wsl.exe -d Ubuntu -- bash /mnt/c/Users/ADMIN/Documents/GitHub/dotasim/scripts/run_st1_v2c.sh
MAIN=/mnt/c/Users/ADMIN/Documents/GitHub/dotasim
cd /mnt/c/Users/ADMIN/Documents/GitHub/dotasim-v3 || exit 1
export PATH="$HOME/dotasim-venv/bin:$PATH" PYTHONPATH="$PWD"
LOG=$MAIN/runs/overnight.log
name=st1_v2c
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$LOG"; }
collapsed() {
  python -c "
import json,sys
r=[json.loads(l) for l in open('$MAIN/runs/$name/log.jsonl') if l.strip()]
sys.exit(0 if len(r)>=8 and sum(x['mean_last_hits'] for x in r[-4:])/4<1.0 else 1)" 2>/dev/null
}
say "=== $name start: v3 code at $(git rev-parse --short HEAD), init bc_v3"
mkdir -p "$MAIN/runs/$name"
(cd "$MAIN" && python.exe scripts/publish_status.py "runs/$name" --every 60 > "runs/$name/publish.log" 2>&1) &
python -m dotasim.train.selfplay --init "$MAIN/runs/bc_v3/policy.pt" --instances 8 --p-valve 1 --p-pool 0 --difficulty 0 --cap 300 \
  --iterations 60 --eval-every 10 --eval-games 12 --device cuda --learner-python /home/wince/dotasim-rocm-venv/bin/python \
  --out "$MAIN/runs/$name" > "$MAIN/runs/$name/train.log" 2>&1 &
pid=$!
STATUS=ok
while kill -0 $pid 2>/dev/null; do
  sleep 60
  if collapsed; then say "$name collapsed (watchdog), stopping it"; kill $pid; sleep 5; kill -9 $pid 2>/dev/null; STATUS=collapsed; fi
done
say "=== $name end ($STATUS): $(tail -c 400 "$MAIN/runs/$name/log.jsonl" 2>/dev/null | grep -o '"mean_last_hits": [0-9.]*' | tail -1)"
touch "$MAIN/runs/$name/DONE"
pkill -9 dota2
