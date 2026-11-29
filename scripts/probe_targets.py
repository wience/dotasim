"""Where does a checkpoint's attack probability go? Plays sampled games vs a Valve bot (as in training) and, on every
decision, splits the target pointer's mass into: deniable allied creeps (under half hp and inside one hit), other
allied creeps under half hp, allied units it cannot attack (creeps at half hp or more, its own hero, towers),
last-hittable enemy creeps, and the rest. Usage (WSL):
  python scripts/probe_targets.py <checkpoint> [games] [difficulty] [cap_s] [force=K] [lh=T]
lh=T: last-hit ceiling. Whenever an enemy creep within 900 will be inside one hit T seconds from now (hp minus the
dps already on it times T), attack the lowest such creep instead of the policy's action. Overrides force=."""
import asyncio
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from dotasim.data.record import SF
from dotasim.env.channel import Action
from dotasim.env.env import Matchup
from dotasim.model.features import _attack_rate, featurize
from dotasim.model.labels import ATTACK
from dotasim.model.net import masked_log_probs
from dotasim.train.policy import NetPolicy
from dotasim.train.rollout import Fleet

S = defaultdict(float)
FORCE = float(next((x.split('=')[1] for x in sys.argv if x.startswith('force=')), 0))   # force=K: attack allied creeps under half hp with hp <= K x my damage
LH = next((float(x.split('=')[1]) for x in sys.argv if x.startswith('lh=')), None)   # lead time in seconds
GAMES = []   # one dict per env instance: final last hits / denies seen
DEATHS = defaultdict(float)   # (enemy|ally creep, cause) -> count over all games


def ledger(self, ws, team, me):
    """Creep-death events for the breakdown (matched in settle()). A creep alive at the previous decision and gone
    (or dead) now has died, unless it left at over half hp (out of vision). Counter gains (our last hits, denies) are
    logged with their time: they lag the death by a tick or more, so they are matched afterwards."""
    lh, dn = max(me.last_hits, 0), max(me.denies, 0)
    t = ws.game_time
    foe = next((u for u in ws.units if u.kind == "hero" and u.team != team), None)
    blh, bdn = (max(getattr(foe, "last_hits", -1), 0), max(getattr(foe, "denies", -1), 0)) if foe else (self.prev_blh, self.prev_bdn)
    if self.prev:
        self.gains += ([(t, "enemy", "mine")] * max(lh - self.prev_lh, 0) + [(t, "ally", "mine")] * max(dn - self.prev_dn, 0)
                       + [(t, "ally", "bot")] * max(blh - self.prev_blh, 0) + [(t, "enemy", "bot")] * max(bdn - self.prev_bdn, 0))
    self.prev_blh, self.prev_bdn = blh, bdn
    cur, hit_by = {}, defaultdict(set)
    for u in ws.units:
        if u.alive and u.attack_target_handle and u.kind == "hero":
            hit_by[u.attack_target_handle].add("me" if u.team == team else "bot")
            if u.team != team:
                S["bot_target_visible"] += 1
    for u in ws.units:
        if u.alive and u.kind == "creep":
            cur[u.handle] = (u, math.hypot(u.x - me.x, u.y - me.y), hit_by[u.handle])
    for h, (u, d, hb) in self.prev.items():
        if h not in cur:
            frac = u.hp / u.hp_max if u.hp_max else 0.0
            self.deaths.append((t, "enemy" if u.team != team else "ally", frac, d, hb))
    self.prev, self.prev_lh, self.prev_dn = cur, lh, dn


def settle(deaths, gains):
    """Match each counter gain to the nearest unmatched death of that side within 1.5 s (prefer ones our hero was
    hitting; ours first, then the bot's), then classify the rest: vision (left over half hp), stolen (our hero
    hitting it, no credit), creeps_near / creeps_far (< 900 from our hero)."""
    used = set()
    for t, side, who in sorted(gains, key=lambda g: g[2] != "mine"):
        c = [((("me" not in hb) if who == "mine" else 0), abs(td - t), i) for i, (td, sd, frac, d, hb) in enumerate(deaths)
             if i not in used and sd == side and abs(td - t) <= 1.5 and frac <= 0.5]
        if c:
            used.add(min(c)[2])
            DEATHS[(side, who)] += 1
        else:
            DEATHS[(side, f"unmatched_{who}")] += 1
    for i, (td, side, frac, d, hb) in enumerate(deaths):
        if i in used:
            continue
        cause = ("vision" if frac > 0.5 else "stolen" if "me" in hb
                 else "creeps_near" if d < 900 else "creeps_far")
        DEATHS[(side, cause)] += 1


def groups(f, ws, team):
    """Boolean masks over the K tokens."""
    me = ws.hero_of(team)
    u = f.units
    ally, creep, alive, frac, hp = u[:, 4] == 0, u[:, 1] == 1, u[:, 14] == 1, u[:, 10], u[:, 11] * 1000.0
    m = f.unit_mask
    low = m & ally & creep & alive & (frac < 0.5)
    deny = low & (hp <= me.attack_damage)
    invalid = m & ally & ~low
    lh = m & (u[:, 15] == 1)
    return {"deny": deny, "low_ally": low & ~deny, "invalid_ally": invalid, "lasthit": lh}


class Probe(NetPolicy):
    def for_env(self, index):
        other = object.__new__(Probe)
        other.__dict__.update(self.__dict__)
        other.states = {}
        other.last = {}
        other.prev, other.prev_lh, other.prev_dn, other.prev_blh, other.prev_bdn = {}, 0, 0, 0, 0
        other.deaths, other.gains = [], []
        other.last["ev"] = (other.deaths, other.gains)
        GAMES.append(other.last)
        return other

    def act(self, obs):
        for team, ws in obs.items():
            me = ws.hero_of(team)
            if me is not None:
                ledger(self, ws, team, me)
            if me is None or not me.alive:
                continue
            self.last.update(lh=max(me.last_hits, 0), dn=max(me.denies, 0))
            f = featurize(ws, team)
            h = self.states.get(team, self.net.initial_state(1))
            with torch.inference_mode():
                logits, _ = self.net(torch.from_numpy(f.units[None]), torch.from_numpy(f.unit_mask[None]),
                                     torch.from_numpy(f.hero[None]), h)
                lp = masked_log_probs(logits, torch.from_numpy(f.type_mask[None]))
            p_att = float(lp["type"][0, ATTACK].exp())
            pt = lp["target"][0].exp().numpy()
            g = groups(f, ws, team)
            S["steps"] += 1
            S["p_attack"] += p_att
            S["p_invalid_ally"] += p_att * pt[g["invalid_ally"]].sum()
            for k in ("deny", "lasthit"):
                if g[k].any():
                    S[f"steps_{k}"] += 1
                    S[f"p_attack_when_{k}"] += p_att
                    S[f"p_target_{k}_given_attack"] += pt[g[k]].sum()
                    S[f"p_target_low_ally_given_attack_when_{k}"] += pt[g["low_ally"]].sum()
            S["steps_low_ally"] += float(g["low_ally"].any() or g["deny"].any())
        acts = super().act(obs)
        if FORCE:   # ceiling test: whenever a creep is deniable (feature 18), attack the lowest one instead
            for team, ws in obs.items():
                me = ws.hero_of(team)
                if me is None or not me.alive:
                    continue
                cands = [u for u in ws.units if u.alive and u.team == team and u.kind == "creep" and u.hp_max
                         and 0 < u.hp < 0.5 * u.hp_max and u.hp <= FORCE * me.attack_damage
                         and math.hypot(u.x - me.x, u.y - me.y) < 900]
                if cands:
                    c = min(cands, key=lambda u: u.hp)
                    acts[team] = Action("attack", c.x, c.y, c.name)
        if LH is not None:   # ceiling test for last hits: the policy positions, a script picks the moment and target
            dps = {}
            for ws in obs.values():
                for u in ws.units:
                    if u.alive and u.attack_target_handle:
                        dps[u.attack_target_handle] = dps.get(u.attack_target_handle, 0.0) + u.attack_damage * _attack_rate(u)
                break
            for team, ws in obs.items():
                me = ws.hero_of(team)
                if me is None or not me.alive:
                    continue
                cands = [u for u in ws.units if u.alive and u.team != team and u.kind == "creep" and u.hp > 0
                         and u.hp - LH * dps.get(u.handle, 0.0) <= me.attack_damage
                         and math.hypot(u.x - me.x, u.y - me.y) < 900]
                if cands:
                    c = min(cands, key=lambda u: u.hp)
                    acts[team] = Action("attack", c.x, c.y, c.name)
                    S["forced_lh"] += 1
        return acts


async def main(ck, games, difficulty, cap_s):
    out = Path("runs/probe_targets"); out.mkdir(parents=True, exist_ok=True)
    policy = Probe(ck, greedy=False)
    matchup = Matchup(heroes={0: SF, 5: SF}, roles={0: "controlled", 5: "valve"}, frames=policy.frames,
                      difficulty=difficulty, cap_s=cap_s)
    fleet = Fleet(min(games, 8), matchup, policy, out / "run")
    await fleet.run(episodes_per_instance=math.ceil(games / min(games, 8)))
    n = S["steps"]
    r = {"checkpoint": str(ck), "steps": n, "p_attack": S["p_attack"] / n, "p_invalid_ally_target": S["p_invalid_ally"] / n,
         "frac_steps_deniable": S["steps_deny"] / n, "frac_steps_lasthittable": S["steps_lasthit"] / n}
    r["forced_lh_per_game"] = S["forced_lh"] / max(len([x for x in GAMES if "lh" in x]), 1)
    g = [x for x in GAMES if "lh" in x]
    for x in g:
        settle(*x["ev"])
    r["bot_target_visible_steps"] = S["bot_target_visible"]
    r["games"] = len(g)
    r["mean_last_hits"] = sum(x["lh"] for x in g) / max(len(g), 1)
    r["mean_denies"] = sum(x["dn"] for x in g) / max(len(g), 1)
    ng = max(len(g), 1)
    for (side, cause), v in sorted(DEATHS.items()):
        r[f"deaths_{side}_{cause}_per_game"] = v / ng
    for k in ("deny", "lasthit"):
        m = max(S[f"steps_{k}"], 1)
        r[f"when_{k}: p_attack"] = S[f"p_attack_when_{k}"] / m
        r[f"when_{k}: p_target_{k}|attack"] = S[f"p_target_{k}_given_attack"] / m
    print(json.dumps({k: (float(v) if not isinstance(v, str) else v) for k, v in r.items()}, indent=1))


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if '=' not in x]
    asyncio.run(main(Path(a[0]), int(a[1]) if len(a) > 1 else 8, int(a[2]) if len(a) > 2 else 4,
                     float(a[3]) if len(a) > 3 else 300))
