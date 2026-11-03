"""Where does the hero go? Per recorded game (scripts/record_policy.py output): first dota_time more than 1500 units
from spawn, closest approach to the lane centre, seconds within 2000 of it, final level and last hits, and the
hero's position every 30 s.  Usage: python scripts/hider_path.py <dir> [<dir> ...]"""
import math
import sys
from pathlib import Path

from dotasim.data.record import load_episode
from dotasim.model.features import CENTER

for d in sys.argv[1:]:
    print("==", d)
    for f in sorted(Path(d).glob("ep*_t2.npz")):
        steps = load_episode(f)
        spawn = None; left = None; closest = 1e9; near_s = 0.0; prev_t = None; path = []
        for ws in steps:
            me = ws.hero_of(2)
            if me is None:
                continue
            if spawn is None:
                spawn = (me.x, me.y)
            d_spawn = math.hypot(me.x - spawn[0], me.y - spawn[1])
            d_c = math.hypot(me.x - CENTER[0], me.y - CENTER[1])
            if left is None and d_spawn > 1500:
                left = ws.dota_time
            closest = min(closest, d_c)
            if prev_t is not None and d_c < 2000:
                near_s += max(ws.dota_time - prev_t, 0)
            prev_t = ws.dota_time
            if not path or ws.dota_time - path[-1][0] >= 30:
                path.append((round(ws.dota_time), round(me.x), round(me.y), round(d_c)))
        last = steps[-1].hero_of(2)
        print(f.name, "left_spawn_at", left, "closest_to_centre", round(closest), "s_within_2000", round(near_s),
              "level", last.level if last else None, "lh", last.last_hits if last else None)
        print("   t,x,y,d_centre:", path)
