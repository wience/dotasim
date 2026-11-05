"""Can this harness deny at all? A scripted policy that walks to the lane and attacks the lowest allied creep under
half health (else the lowest enemy creep), two games vs the passive bot. Prints last hits, denies and the Lua
exec/mismatch counters. Usage (WSL): python scripts/probe_deny.py [games] [cap_s] [alt]  (alt: a move after every attack)"""
import asyncio
import math
import sys
from pathlib import Path

from dotasim.data.record import SF
from dotasim.env.env import Matchup
from dotasim.env.worldstate import WorldState
from dotasim.model.features import CENTER
from dotasim.env.channel import Action
from dotasim.train.rollout import Fleet


class DenyPolicy:
    frames = 5

    def __init__(self, alternate: bool = False):
        self.alternate, self.n = alternate, 0   # alternate: a move order after every attack, the pattern a trained policy produces

    def act(self, obs: dict[int, WorldState]) -> dict[int, Action]:
        out = {}
        self.n += 1
        for team, ws in obs.items():
            me = ws.hero_of(team)
            if me is None:
                out[team] = Action()
                continue
            if self.alternate and self.n % 2 == 0:
                out[team] = Action("move", me.x + 50, me.y + 50)
                continue
            dist = lambda u: math.hypot(u.x - me.x, u.y - me.y)
            creeps = [u for u in ws.units if u.kind == "creep" and u.alive and u.hp_max and dist(u) < 900]
            allies = [u for u in creeps if u.team == team and u.hp / u.hp_max < 0.5]
            enemies = [u for u in creeps if u.team != team]
            if allies:
                c = min(allies, key=lambda u: u.hp); out[team] = Action("attack", c.x, c.y, c.name)
            elif enemies:
                c = min(enemies, key=lambda u: u.hp); out[team] = Action("attack", c.x, c.y, c.name)
            else:
                near = [u for u in ws.units if u.kind == "creep" and u.alive and u.team == team]
                tx, ty = (min(near, key=dist).x, min(near, key=dist).y) if near else CENTER
                out[team] = Action("move", tx, ty)
        return out


async def main(games: int, cap_s: float) -> None:
    out = Path("runs/probe_deny"); out.mkdir(parents=True, exist_ok=True)
    matchup = Matchup(heroes={0: SF, 5: SF}, roles={0: "controlled", 5: "valve"}, frames=5, difficulty=0, cap_s=cap_s)
    fleet = Fleet(games, matchup, DenyPolicy(alternate="alt" in sys.argv), out / "run")
    last: dict[int, WorldState] = {}

    def on_step(i, obs, done, info):
        if 2 in obs:
            last[i] = obs[2]
        if done:
            me = last[i].hero_of(2) if i in last else None
            print(f"game {i}: ended={info.get('post_game') and 'post_game' or 'cap'} last_hits={me.last_hits if me else -1} "
                  f"denies={me.denies if me else -1} level={me.level if me else -1} lua_mismatch={info.get('lua_mismatch')} lua_timeouts={info.get('lua_timeouts')}", flush=True)

    fleet.on_step = on_step
    totals = await fleet.run(episodes_per_instance=1)
    print({"episodes": totals.get("episodes"), "steps": totals.get("steps")})


if __name__ == "__main__":
    a = sys.argv[1:]
    a = [x for x in a if x != "alt"]
    asyncio.run(main(int(a[0]) if a else 2, float(a[1]) if len(a) > 1 else 300))
