"""Where does a checkpoint's attack probability go? Plays sampled games vs a Valve bot (as in training) and, on every
decision, splits the target pointer's mass into: deniable allied creeps (under half hp and inside one hit), other
allied creeps under half hp, allied units it cannot attack (creeps at half hp or more, its own hero, towers),
last-hittable enemy creeps, and the rest. Usage (WSL):
  python scripts/probe_targets.py <checkpoint> [games] [difficulty] [cap_s] [force=K] [lh=T]
lh=T: last-hit ceiling. Whenever an enemy creep within 900 will be inside one hit T seconds from now (hp minus the
dps already on it times T), attack the lowest such creep instead of the policy's action. Overrides force=.
oracle=L: predictive last hit. Our hit lands after L + attack cooldown left + walk into range + attack point + projectile
flight; attack the creep whose hp minus the dps on it over that time is in (0, our minimum damage after armor]."""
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
from dotasim.model.features import canon_sign
from dotasim.model.labels import ATTACK, MOVE, N_DIRS, direction_bin
from dotasim.model.net import masked_log_probs
from dotasim.train.policy import NetPolicy
from dotasim.train.rollout import Fleet

S = defaultdict(float)
FORCE = float(next((x.split('=')[1] for x in sys.argv if x.startswith('force=')), 0))   # force=K: attack allied creeps under half hp with hp <= K x my damage
ORACLE = next((float(x.split('=')[1]) for x in sys.argv if x.startswith('oracle=')), None)   # extra latency, s
STICKY = 'sticky=1' in sys.argv   # oracle fires once, then no-ops until the attack launches (no re-issued orders)
HUNT_R = float(next((x.split('=')[1] for x in sys.argv if x.startswith('hunt_r=')), 1300))   # engage range
DUEL = 'duel=1' in sys.argv   # hunt only with an edge (ready razes can kill, or hp lead >= DUEL_MARGIN), retreat after
DUEL_MARGIN = float(next((x.split('=')[1] for x in sys.argv if x.startswith('margin=')), 0.15))
RAZE_DMG = (0, 90, 160, 230, 300)   # by ability level; the enemy takes 0.75 of it (base magic resistance)
HUNT = 'hunt=1' in sys.argv   # teacher: with a raze ready and hp over 40%, walk to that raze's range facing the enemy hero, then cast
RAZE = 'raze=1' in sys.argv   # ceiling: cast a ready raze whenever the enemy hero is inside its circle
DISCRETE = 'discrete=1' in sys.argv   # oracle predicts each attacker's next hits from its attack timer
SF_POINT, SF_PROJ, SF_MOVE, SF_VAR = 0.5, 1200.0, 315.0, 3   # Shadow Fiend: attack point, projectile speed, move speed, damage variance
LH = next((float(x.split('=')[1]) for x in sys.argv if x.startswith('lh=')), None)   # lead time in seconds
FLEE = next((float(x.split('=')[1]) for x in sys.argv if x.startswith('flee=')), None)   # walk to the fountain under this hp
FLEE_UP = float(next((x.split('=')[1] for x in sys.argv if x.startswith('flee_up=')), 0.8))   # ... until over this
CAP_S = 300.0
GAMES = []   # one dict per env instance: final last hits / denies seen
RESULTS: list = []   # filled by fleet.on_step in main
DEATHS = defaultdict(float)   # (enemy|ally creep, cause) -> count over all games


def ledger(self, ws, team, me):
    """Creep-death events for the breakdown (matched in settle()). A creep alive at the previous decision and gone
    (or dead) now has died, unless it left at over half hp (out of vision). Counter gains (our last hits, denies) are
    logged with their time: they lag the death by a tick or more, so they are matched afterwards."""
    lh, dn = max(me.last_hits, 0), max(me.denies, 0)
    t = ws.game_time
    fst = ws.stats.get(5 if team == 2 else 0, {})   # the bot's counters, kept by the env whether or not it is in vision
    blh = max(fst.get("last_hits", self.prev_blh), 0)
    bdn = max(fst.get("denies", self.prev_bdn), 0)
    if self.prev:
        self.gains += ([(t, "enemy", "mine")] * max(lh - self.prev_lh, 0) + [(t, "ally", "mine")] * max(dn - self.prev_dn, 0)
                       + [(t, "ally", "bot")] * max(blh - self.prev_blh, 0) + [(t, "enemy", "bot")] * max(bdn - self.prev_bdn, 0))
    self.prev_blh, self.prev_bdn = blh, bdn
    if self.prev and me.last_attack_time > 0 and me.last_attack_time != self.prev_lat:   # the hero launched an attack
        tg = self.prev_target   # the projectile can land before this decision: read the target as it was last time
        kind = "none" if tg is None else f"{'enemy' if tg.team != team else 'ally'}_{tg.kind}"
        if tg is not None and tg.kind == "creep" and tg.hp_max:
            kind += "_low" if tg.hp <= me.attack_damage * 1.5 else "_high"
        S[f"hero_attack_{kind}"] += 1
    self.prev_lat = me.last_attack_time
    self.prev_target = next((u for u in ws.units if u.handle == me.attack_target_handle), None)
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


def follow(self, ws, team, me):
    """After a sticky oracle launch: did the creep die to us (our last-hit counter rose), die to someone else first
    (fired too late, or its hp fell faster than predicted), or survive our hit for a second (fired too early, or our
    damage overestimated)? Razes: executed = the raze went on cooldown; hit = the enemy hero lost hp within 1 s."""
    t = ws.game_time
    if self.follow:   # judged at the predicted impact: gone before it = too late, alive after it = too early
        h, t0, lh0, ti, judged = self.follow
        u = next((u for u in ws.units if u.handle == h and u.alive), None)
        if max(me.last_hits, 0) > lh0:
            S["follow_mine"] += 1
            self.follow = None
        elif not judged and u is None and t < ti:
            S["follow_dead_before_impact"] += 1
            self.follow = None
        elif not judged and t >= ti + 0.1:
            if u is not None:
                S["follow_alive_after_impact"] += 1
                S["follow_survived_hp_left"] += u.hp
                self.follow = None
            else:
                self.follow = (h, t0, lh0, ti, True)   # died around impact: wait for our counter
        elif t - t0 > 2.0:
            S["follow_died_at_impact_not_ours"] += 1
            self.follow = None
    # razes: the enemy's hp fraction from the env cache (survives fog); the baseline is the PREVIOUS decision's value,
    # since the damage can land on the same tick the cooldown first shows
    frac = ws.stats.get(5 if team == 2 else 0, {}).get("hp_frac")
    foe = next((u for u in ws.units if u.kind == "hero" and u.team != team), None)
    if foe is not None and foe.hp_max:
        self.foe_hp_max = foe.hp_max
    for aid, lvl, cdr, ok in me.abilities:
        if aid in (5059, 5060, 5061):
            was = self.razes.get(aid, (0.0, None))
            pend = was[1]
            if cdr > 0 and was[0] <= 0 and self.prev_frac is not None:
                S["raze_executed"] += 1
                pend = [t, self.prev_frac, self.prev_frac]   # cast time, baseline, lowest seen since
            if pend and frac is not None:
                pend[2] = min(pend[2], frac)
                if t - pend[0] > 1.0:
                    drop = pend[1] - pend[2]
                    if drop > 0.08:   # one level-1 raze after magic resist is ~67 hp, ~11% of an early hero
                        S["raze_hit"] += 1
                        S["raze_damage"] += drop * self.foe_hp_max
                    pend = None
            self.razes[aid] = (cdr, pend)
    if frac is not None:   # can a kill be reached at all: how low does the enemy get, and for how long
        self.last["minf"] = min(self.last.get("minf", 1.0), frac)
        if self.prev_frac is not None and frac < 0.35:
            self.last["low_s"] = self.last.get("low_s", 0.0) + max(0.0, t - self.last.get("tprev", t))
    self.last["tprev"] = t
    self.last["lvl"] = me.level
    self.last["fd"] = ws.player_deaths.get(5 if team == 2 else 0, self.last.get("fd", 0))   # the enemy's deaths, any killer
    self.last["rz"] = "".join(str(a[1]) for a in me.abilities if a[0] in (5059, 5060, 5061))
    self.prev_frac = frac


def incoming(ws, now, horizon):
    """Damage each unit takes in (now, now + horizon], counted hit by hit: every unit attacking it lands its next
    attacks at last_attack_time + k / attacks_per_second (+ projectile flight for ranged creeps and towers).
    Melee lane creeps (armor 2) take 0.893 of it."""
    out = {}
    for a in ws.units:
        if not (a.alive and a.attack_target_handle and a.attacks_per_second > 0 and a.last_attack_time > 0):
            continue
        tgt = next((u for u in ws.units if u.handle == a.attack_target_handle), None)
        if tgt is None:
            continue
        period = 1.0 / a.attacks_per_second
        travel = (math.hypot(tgt.x - a.x, tgt.y - a.y) / (750.0 if a.kind == "tower" else 900.0)
                  if ("ranged" in a.name or a.kind == "tower") else 0.0)
        hit = a.last_attack_time + travel
        while hit <= now:
            hit += period
        n = 0
        while hit <= now + horizon:
            n += 1
            hit += period
        if n:
            out[tgt.handle] = out.get(tgt.handle, 0.0) + n * a.attack_damage * (0.893 if "melee" in tgt.name else 1.0)
    return out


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
        other.fire = None
        other.prev_lat, other.prev_target, other.follow, other.razes = 0.0, None, None, {}
        other.cast_until = 0.0
        other.retreat_until = 0.0
        other.prev_frac, other.foe_hp_max = None, 600
        other.foe_track = None
        other.my_track = None
        other.last["ev"] = (other.deaths, other.gains)
        GAMES.append(other.last)
        return other

    def act(self, obs):
        for team, ws in obs.items():
            me = ws.hero_of(team)
            if me is not None:
                ledger(self, ws, team, me)
                self.last["d"] = ws.player_deaths.get(0 if team == 2 else 5, self.last.get("d", 0))
                follow(self, ws, team, me)
            if me is None or not me.alive:
                continue
            if self.my_track is not None:   # does 'facing' match the direction we actually moved?
                mx, my = me.x - self.my_track[0], me.y - self.my_track[1]
                if math.hypot(mx, my) > 30:
                    mv = math.degrees(math.atan2(my, mx))
                    S["facing_n"] += 1
                    S["facing_err"] += abs((me.facing - mv + 180) % 360 - 180)
                    S["facing_err_neg"] += abs((-me.facing - mv + 180) % 360 - 180)
                    S["facing_err_90"] += abs((90 - me.facing - mv + 180) % 360 - 180)
            self.my_track = (me.x, me.y)
            self.last.update(lh=max(me.last_hits, 0), dn=max(me.denies, 0), k=me.kills, t=round(ws.dota_time))
            if math.hypot(me.x - (-7000.0 if team == 2 else 7000.0), me.y - (-6500.0 if team == 2 else 6400.0)) < 3000:
                S["home_ticks"] += 1   # in our base (walking home, healing, or idling there)
            # end-of-game snapshot (the ending death/tower never reaches the stream: the last tick before it is the evidence)
            tw = lambda tm: next((u for u in ws.units if u.kind == "tower" and u.team == tm and u.alive and "tower1_mid" in u.name), None)
            own_t, foe_t, foe = tw(team), tw(5 - team), ws.hero_of(5 - team)
            on_me = [u.kind for u in ws.units if u.team != team and u.alive and u.attack_target_handle == me.handle]
            self.last["end"] = (f"hp{me.hp / max(me.hp_max, 1):.2f}/tw{(own_t.hp / own_t.hp_max) if own_t else 0:.2f}"
                                f"/ftw{(foe_t.hp / foe_t.hp_max) if foe_t else 0:.2f}"
                                f"/dh{math.hypot(foe.x - me.x, foe.y - me.y) if foe is not None and foe.alive else -1:.0f}"
                                f"/dt{math.hypot(foe_t.x - me.x, foe_t.y - me.y) if foe_t else -1:.0f}"
                                f"/on:{on_me.count('hero')}h{on_me.count('tower')}t{len(on_me) - on_me.count('hero') - on_me.count('tower')}c")
            if me.hp < 0.3 * me.hp_max:   # last time we were low: the same picture, kept if the final tick is a respawn
                self.last["low"] = self.last["end"]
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
            S["p_cast"] += float(lp["type"][0, 3:].exp().sum())
            S["castable_steps"] += float(f.type_mask[3:].any())
            if me.hp < 0.5 * me.hp_max:   # flee compliance: the policy's own p(move toward our fountain) when under half hp
                sg = canon_sign(team)
                b = direction_bin(sg * ((-7000.0 if team == 2 else 7000.0) - me.x), sg * ((-6500.0 if team == 2 else 6400.0) - me.y))
                pd = lp["dir"][0].exp()
                S["low_steps"] += 1
                S["p_flee"] += float(lp["type"][0, MOVE].exp()) * float(sum(pd[(b + k) % N_DIRS] for k in (-1, 0, 1)))
            foe = next((u for u in ws.units if u.kind == "hero" and u.team != team and u.alive), None)
            if foe is not None:
                fd = math.hypot(foe.x - me.x, foe.y - me.y)
                S["foe_visible_steps"] += 1
                S[f"foe_dist_{min(int(fd // 500) * 500, 3000):04d}"] += 1
                S["foe_within_700_steps"] += float(fd < 750)
                S["p_cast_foe_within_700"] += float(lp["type"][0, 3:].exp().sum()) * (fd < 750)
            S["p_invalid_ally"] += p_att * pt[g["invalid_ally"]].sum()
            for k in ("deny", "lasthit"):
                if g[k].any():
                    S[f"steps_{k}"] += 1
                    S[f"p_attack_when_{k}"] += p_att
                    S[f"p_target_{k}_given_attack"] += pt[g[k]].sum()
                    S[f"p_target_low_ally_given_attack_when_{k}"] += pt[g["low_ally"]].sum()
            S["steps_low_ally"] += float(g["low_ally"].any() or g["deny"].any())
        acts = super().act(obs)
        self.policy_acts = dict(acts)   # what the policy itself chose: anything else in acts was overridden (fight_distill reads it)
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
        if RAZE:
            for team, ws in obs.items():
                me = ws.hero_of(team)
                foe = next((u for u in ws.units if u.kind == "hero" and u.team != team and u.alive), None)
                if me is None or not me.alive:
                    continue
                if ws.game_time < self.cast_until:   # let the 0.55 s cast point finish: no order may cancel it
                    acts[team] = Action()
                    continue
                if foe is None:
                    continue
                c, sn = math.cos(math.radians(me.facing)), math.sin(math.radians(me.facing))
                ready = {a[0]: a[3] for a in me.abilities}
                for j, (aid, reach) in enumerate(zip((5059, 5060, 5061), (200, 450, 700))):
                    if ready.get(aid) and math.hypot(me.x + c * reach - foe.x, me.y + sn * reach - foe.y) < 200:
                        acts[team] = Action("cast", me.x, me.y, f"nevermore_shadowraze{j + 1}")
                        S["raze_casts"] += 1
                        self.cast_until = ws.game_time + 0.7
                        break
        if HUNT:
            for team, ws in obs.items():
                if 'save_mana=1' in sys.argv and acts.get(team) is not None and acts[team].kind == "cast":
                    acts[team] = Action()   # the policy's own razes (mostly into creeps) leave no mana for a fight
                    S["hunt_blocked_policy_cast"] += 1
                me = ws.hero_of(team)
                foe = next((u for u in ws.units if u.kind == "hero" and u.team != team and u.alive), None)
                if me is None or not me.alive or ws.game_time < self.cast_until:
                    if me is not None and me.alive:
                        acts[team] = Action()
                    continue
                if DUEL:
                    own = next((u for u in ws.units if u.kind == "tower" and u.team == team and u.alive and "tower1_mid" in u.name), None)
                    my_f = me.hp / me.hp_max if me.hp_max else 0.0
                    foe_f = foe.hp / foe.hp_max if foe is not None and foe.hp_max else 1.0
                    if foe is not None and my_f < 0.45 and foe_f > my_f and ws.game_time >= self.retreat_until:
                        self.retreat_until = ws.game_time + 4.0   # losing the trade: back off to our tower
                        S["duel_retreat_losing"] += 1
                    if ws.game_time < self.retreat_until:
                        if own is not None:
                            acts[team] = Action("move", own.x, own.y)
                        continue
                if foe is None:
                    S["hunt_skip_no_foe"] += 1
                    continue
                hp_min = float(next((x.split('=')[1] for x in sys.argv if x.startswith('hunt_hp=')), 0.4))
                if not me.hp_max or me.hp < hp_min * me.hp_max:
                    S["hunt_skip_low_hp"] += 1
                    continue
                lead = float(next((x.split('=')[1] for x in sys.argv if x.startswith('lead=')), 0))
                pv = self.foe_track
                self.foe_track = (ws.game_time, foe.x, foe.y)
                fx, fy = foe.x, foe.y
                if lead and pv and 0 < ws.game_time - pv[0] < 0.6:   # where the enemy will be when the raze goes off
                    vx, vy = (foe.x - pv[1]) / (ws.game_time - pv[0]), (foe.y - pv[2]) / (ws.game_time - pv[0])
                    fx, fy = foe.x + vx * lead, foe.y + vy * lead
                dx, dy = fx - me.x, fy - me.y
                dist = math.hypot(dx, dy)
                ready = [(aid, reach, j) for j, (aid, reach) in enumerate(zip((5059, 5060, 5061), (200, 450, 700)))
                         if any(a[0] == aid and a[3] for a in me.abilities)]
                dive = 'dive=1' in sys.argv and foe_f < 0.25 and my_f > 0.5   # a low bot runs to its tower: follow it in
                if DUEL and 'chase=1' in sys.argv and foe_f < 0.35 and my_f > foe_f + 0.1 and dist < 1200 and (dive or not any(
                        u.kind == "tower" and u.team != team and u.alive and math.hypot(u.x - foe.x, u.y - foe.y) < 850
                        for u in ws.units)):
                    acts[team] = Action("attack", foe.x, foe.y, foe.name)   # finish it: right-click and follow
                    S["duel_chase"] += 1
                    continue
                if not ready:
                    S["hunt_skip_no_raze"] += 1
                    rz = [a for a in me.abilities if a[0] in (5059, 5060, 5061)]
                    S["hunt_skip_noraze_some_off_cooldown" if any(a[2] <= 0 for a in rz) else "hunt_skip_noraze_all_on_cooldown"] += 1
                    continue
                kill = False
                if DUEL:
                    lv = {a[0]: a[1] for a in me.abilities}
                    burst = sum(0.75 * RAZE_DMG[min(lv.get(a, 0), 4)] for a, _, _ in ready)
                    kill = burst >= foe.hp
                    if not kill and not (my_f - foe_f >= DUEL_MARGIN and my_f >= 0.6):
                        S["duel_skip_no_edge"] += 1
                        continue
                    S["duel_engage_kill" if kill else "duel_engage_poke"] += 1
                if dist > HUNT_R:
                    S["hunt_skip_far"] += 1
                    continue
                if 'safe=1' in sys.argv and any(u.kind == "tower" and u.team != team and u.alive and
                                                (math.hypot(u.x - me.x, u.y - me.y) < 850 or math.hypot(u.x - foe.x, u.y - foe.y) < 850)
                                                for u in ws.units):
                    S["hunt_skip_tower"] += 1
                    continue
                aid, reach, j = min(ready, key=lambda r: abs(dist - r[1]))
                ang = math.degrees(math.atan2(dy, dx))
                off = abs((me.facing - ang + 180) % 360 - 180)
                ux, uy = dx / max(dist, 1), dy / max(dist, 1)
                S["hunt_steps"] += 1
                if abs(dist - reach) < 130 and off < 15:
                    acts[team] = Action("cast", me.x, me.y, f"nevermore_shadowraze{j + 1}")
                    S["raze_casts"] += 1
                    S["hunt_cast_dist_err"] += abs(dist - reach)
                    self.cast_until = ws.game_time + 0.7
                    if DUEL and not kill and len(ready) == 1 and foe_f >= 0.35:   # poke done, nothing left: walk away before the bot answers
                        self.retreat_until = ws.game_time + 3.5
                        S["duel_retreat_after_poke"] += 1
                elif abs(dist - reach) < 130:   # in range, turn: a short step toward the enemy
                    acts[team] = Action("move", me.x + ux * 40, me.y + uy * 40)
                else:   # stand at that raze's range on the line to the enemy
                    acts[team] = Action("move", fx - ux * reach, fy - uy * reach)
        if ORACLE is not None:   # predictive last hit: when will our hit land, and what will the creep have left then?
            dps = {}
            ws0 = next(iter(obs.values()))
            for u in ws0.units:
                if u.alive and u.attack_target_handle:
                    dps[u.attack_target_handle] = dps.get(u.attack_target_handle, 0.0) + u.attack_damage * _attack_rate(u)
            for team, ws in obs.items():
                me = ws.hero_of(team)
                if me is None or not me.alive:
                    continue
                if STICKY and self.fire:
                    h, t0, lat0 = self.fire
                    if me.last_attack_time != lat0:
                        tgt = next((u for u in ws.units if u.handle == h), None)
                        dist = math.hypot(tgt.x - me.x, tgt.y - me.y) if tgt else 0.0
                        self.follow = (h, ws.game_time, max(me.last_hits, 0), ws.game_time + dist / SF_PROJ, False)
                        S["launch_n"] += 1
                        S["launch_s"] += ws.game_time - t0
                        self.fire = None
                        acts[team] = Action()
                        continue
                    if not any(u.handle == h and u.alive for u in ws.units) or ws.game_time - t0 > 2.0:
                        S["fire_lost"] += 1
                        self.fire = None
                    else:
                        acts[team] = Action()
                        continue
                rate = _attack_rate(me)
                cd = max(0.0, 1.0 / rate - (ws.game_time - me.last_attack_time)) if me.last_attack_time > 0 and rate > 0 else 0.0
                point = SF_POINT / me.attack_speed if me.attack_speed > 0 else SF_POINT
                # which clock last_attack_time is on: the one where attacking creeps last swung 0-3 s ago
                gaps = [(ws.game_time - a.last_attack_time, ws.dota_time - a.last_attack_time) for a in ws.units
                        if a.alive and a.kind == "creep" and a.attack_target_handle and a.last_attack_time > 0]
                use_dota = bool(gaps) and sum(0 <= g[1] < 3 for g in gaps) > sum(0 <= g[0] < 3 for g in gaps)
                S["clock_dota" if use_dota else "clock_game"] += bool(gaps)
                now = ws.dota_time if use_dota else ws.game_time
                cd = max(0.0, 1.0 / rate - (now - me.last_attack_time)) if me.last_attack_time > 0 and rate > 0 else 0.0
                best = None
                for u in ws.units:
                    if not (u.alive and u.team != team and u.kind == "creep" and u.hp > 0):
                        continue
                    d = math.hypot(u.x - me.x, u.y - me.y)
                    if d > 900:
                        continue
                    t = ORACLE + max(cd, point) + max(0.0, d - me.attack_range) / SF_MOVE + min(d, me.attack_range) / SF_PROJ
                    if DISCRETE:
                        left = u.hp - incoming(ws, now, t).get(u.handle, 0.0)
                    else:
                        left = u.hp - t * dps.get(u.handle, 0.0)
                    dmg = (me.attack_damage - SF_VAR) * (0.893 if "melee" in u.name else 1.0)   # melee lane creeps: armor 2
                    if 0 < left <= dmg and (best is None or left < best[0]):
                        best = (left, u)
                if best:
                    u = best[1]
                    acts[team] = Action("attack", u.x, u.y, u.name)
                    S["forced_lh"] += 1
                    if STICKY:
                        self.fire = (u.handle, ws.game_time, me.last_attack_time)
        if FLEE is not None:   # every loss read on 2026-12-02 was our hero razed down at 550-830 from the bot: walk home when low
            for team, ws in obs.items():
                me = ws.hero_of(team)
                if me is None or not me.alive:
                    self.fleeing = False
                    continue
                f = me.hp / max(me.hp_max, 1)
                if f < FLEE and not getattr(self, "fleeing", False):
                    self.fleeing = True
                    S["flee_n"] += 1
                elif f >= FLEE_UP:
                    self.fleeing = False
                if getattr(self, "fleeing", False):
                    fx, fy = (-7000.0, -6500.0) if team == 2 else (7000.0, 6400.0)   # own fountain (heals)
                    acts[team] = Action("move", fx, fy)
                    S["flee_ticks"] += 1
        return acts


async def main(ck, games, difficulty, cap_s):
    global CAP_S
    CAP_S = cap_s
    out = Path("runs/probe_targets"); out.mkdir(parents=True, exist_ok=True)
    policy = Probe(ck, greedy=False)
    matchup = Matchup(heroes={0: SF, 5: SF}, roles={0: "controlled", 5: "valve"}, frames=policy.frames,
                      difficulty=difficulty, cap_s=cap_s)
    fleet = Fleet(min(games, 8), matchup, policy, out / "run")
    results = RESULTS   # (winner team or None, game_time) per finished game, from the env (fort line = 1v1 rules ended it)
    fleet.on_step = lambda i, obs, done, info: results.append((info.get("winner"), round(info.get("game_time", 0)))) if done else None
    await fleet.run(episodes_per_instance=math.ceil(games / min(games, 8)))
    n = S["steps"]
    r = {"checkpoint": str(ck), "steps": n, "p_attack": S["p_attack"] / n, "p_invalid_ally_target": S["p_invalid_ally"] / n,
         "frac_steps_deniable": S["steps_deny"] / n, "frac_steps_lasthittable": S["steps_lasthit"] / n}
    r["forced_lh_per_game"] = S["forced_lh"] / max(len([x for x in GAMES if "lh" in x]), 1)
    g = [x for x in GAMES if "lh" in x]
    for x in g:
        settle(*x["ev"])
    r["p_cast"] = S["p_cast"] / n
    r["flee_compliance"] = S["p_flee"] / max(S["low_steps"], 1)   # p(move within one bin of home) under 50% hp
    r["low_hp_s_per_game"] = S["low_steps"] * 0.167 / max(len([x for x in GAMES if "lh" in x]), 1)
    r["deaths_incl_final"] = (sum(x.get("d", 0) for x in GAMES if "lh" in x) + sum(1 for w, _ in RESULTS if w == 3)) / max(len([x for x in GAMES if "lh" in x]), 1)
    r["frac_steps_castable"] = S["castable_steps"] / n
    r["frac_steps_foe_visible"] = S["foe_visible_steps"] / n
    r["foe_dist_hist"] = {k[9:]: S[k] / max(S["foe_visible_steps"], 1) for k in sorted(S) if k.startswith("foe_dist_")}
    r["frac_steps_foe_within_750"] = S["foe_within_700_steps"] / n
    r["p_cast_when_foe_within_750"] = S["p_cast_foe_within_700"] / max(S["foe_within_700_steps"], 1)
    r["bot_target_visible_steps"] = S["bot_target_visible"]
    for k in sorted(S):
        if k.startswith("hero_attack_"):
            r[f"{k}_per_game"] = S[k] / max(len(g), 1)
    if S["clock_dota"] or S["clock_game"]:
        r["clock_dota_ticks"], r["clock_game_ticks"] = S["clock_dota"], S["clock_game"]
    if S["launch_n"] or S["fire_lost"]:
        r["sticky_launches"], r["sticky_lost"] = S["launch_n"], S["fire_lost"]
        r["sticky_mean_launch_s"] = S["launch_s"] / max(S["launch_n"], 1)
    r["games"] = len(g)
    r["mean_last_hits"] = sum(x["lh"] for x in g) / max(len(g), 1)
    r["mean_denies"] = sum(x["dn"] for x in g) / max(len(g), 1)
    r["per_game_foe_minhp_lowsec_lvl_raze"] = " ".join(
        f"{x.get('minf', 1):.2f}/{x.get('low_s', 0):.0f}/{x.get('lvl', 0)}/{x.get('rz', '')}/fd{x.get('fd', 0)}" for x in g)
    r["per_game_lh_k_d_t"] = " ".join(f"{x['lh']}/{x.get('k', 0)}/{x.get('d', 0)}/{x.get('t', 0)}" for x in g)
    r["results_winner_time"] = " ".join(f"{w}@{t}" for w, t in results)
    if S["flee_n"]:
        r["flee_per_game"], r["flee_s_per_game"] = S["flee_n"] / max(len(g), 1), S["flee_ticks"] * 0.167 / max(len(g), 1)
    r["home_s_per_game"] = S["home_ticks"] * 0.167 / max(len(g), 1)
    r["per_game_end"] = " | ".join(f"t{x.get('t', 0)} d{x.get('d', 0)} {x.get('end', '')} low:{x.get('low', '-')}" for x in g)
    r["wins_team2"] = sum(1 for w, _ in results if w == 2)   # the controlled hero is Radiant (team 2) in this matchup
    r["losses"] = sum(1 for w, _ in results if w == 3)
    r["early_end_games"] = sum(1 for x in g if x.get("t", 0) < CAP_S - 5)
    r["mean_kills"] = sum(x.get("k", 0) for x in g) / max(len(g), 1)
    r["mean_deaths"] = sum(x.get("d", 0) for x in g) / max(len(g), 1)
    if S["facing_n"]:
        r["facing_vs_motion_err_deg"] = S["facing_err"] / S["facing_n"]
        r["facing_neg_err_deg"] = S["facing_err_neg"] / S["facing_n"]
        r["facing_90minus_err_deg"] = S["facing_err_90"] / S["facing_n"]
    r["hunt_steps_per_game"] = S["hunt_steps"] / max(len(g), 1)
    for k in sorted(S):
        if k.startswith("hunt_skip") or k.startswith("duel_") or k == "hunt_blocked_policy_cast":
            r[k] = S[k] / max(len(g), 1)
    r["raze_orders_per_game"] = S["raze_casts"] / max(len(g), 1)
    r["raze_executed_per_game"] = S["raze_executed"] / max(len(g), 1)
    r["raze_hit_per_game"] = S["raze_hit"] / max(len(g), 1)
    r["raze_damage_per_game"] = S["raze_damage"] / max(len(g), 1)
    for k in ("follow_mine", "follow_dead_before_impact", "follow_alive_after_impact", "follow_died_at_impact_not_ours"):
        if S[k]:
            r[k] = S[k]
    if S["follow_alive_after_impact"]:
        r["follow_alive_mean_hp_left"] = S["follow_survived_hp_left"] / S["follow_alive_after_impact"]
    ng = max(len(g), 1)
    for (side, cause), v in sorted(DEATHS.items()):
        r[f"deaths_{side}_{cause}_per_game"] = v / ng
    for k in ("deny", "lasthit"):
        m = max(S[f"steps_{k}"], 1)
        r[f"when_{k}: p_attack"] = S[f"p_attack_when_{k}"] / m
        r[f"when_{k}: p_target_{k}|attack"] = S[f"p_target_{k}_given_attack"] / m
    print(json.dumps({k: (v if isinstance(v, (str, dict)) else float(v)) for k, v in r.items()}, indent=1))


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if '=' not in x]
    asyncio.run(main(Path(a[0]), int(a[1]) if len(a) > 1 else 8, int(a[2]) if len(a) > 2 else 4,
                     float(a[3]) if len(a) > 3 else 300))
