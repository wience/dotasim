"""Record a checkpoint's games vs Valve (its own team's worldstates) so a collapsed policy can be watched offline.
Usage: python scripts/record_policy.py <checkpoint> <out> [games] [instances] [difficulty] [cap_s]
Output: <out>/ep<NNNN>_t2.npz (record.py layout); analyse with scripts/hider_path.py."""
import asyncio
import math
import sys
from pathlib import Path

from dotasim.data.record import SF, _Recorder
from dotasim.env.env import Matchup
from dotasim.train.policy import NetPolicy
from dotasim.train.rollout import Fleet


async def main(ck: Path, out: Path, games: int, instances: int, difficulty: int, cap_s: float) -> None:
    out.mkdir(parents=True, exist_ok=True)
    policy = NetPolicy(ck)
    matchup = Matchup(heroes={0: SF, 5: SF}, roles={0: "controlled", 5: "valve"}, frames=getattr(policy, "frames", 5),
                      difficulty=difficulty, cap_s=cap_s, watch_teams=(2,))
    n = min(instances, games)
    fleet = Fleet(n, matchup, policy, out / "run")
    rec = _Recorder(fleet, out, (2,))
    fleet.on_step = rec
    totals = await fleet.run(episodes_per_instance=math.ceil(games / n))
    rec.close()
    print({"episodes": totals.get("episodes"), "steps": totals.get("steps"), "recorded": rec.episode})


if __name__ == "__main__":
    a = sys.argv[1:]
    asyncio.run(main(Path(a[0]), Path(a[1]), int(a[2]) if len(a) > 2 else 3, int(a[3]) if len(a) > 3 else 3,
                     int(a[4]) if len(a) > 4 else 0, float(a[5]) if len(a) > 5 else 300))
