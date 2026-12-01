"""Distill the duel teacher (scripts/probe_targets.py hunt=1 duel=1 ...) into a checkpoint, as deny_distill.py did
for denies. The policy almost never casts (p 0.008 a decision); the teacher razes when it has an edge, retreats,
chases a low enemy. Over 48 ten-minute games vs unfair it lost 12.5% (the policy 25%), never won (2026-11-30).

collect: sampled games where the teacher overrides the policy (its flags below); every decision stores the inputs,
         the GRU state, the policy's log-probs, and the teacher's action as labels when it overrode.
train:   cross-entropy to the teacher's action on its decisions, 5 x KL to the original on all others.
Usage (WSL, 8 games per collect: the probe has no per-episode reset):
  python scripts/fight_distill.py collect <checkpoint> <out.npz> [cap_s]
  python scripts/fight_distill.py train <checkpoint> <data.npz>[,<data2.npz>...] <out.pt> [steps]"""
import asyncio
import math
import sys
from pathlib import Path

import os
TEACHER = os.environ.get("TEACHER", "hunt=1 duel=1 margin=0.0 chase=1 dive=1 hunt_r=1500 save_mana=1 lead=0.6 safe=1 "
                         "hunt_hp=0.4").split()   # TEACHER="flee=0.5": the walk-home rule alone (2026-12-02)
if len(sys.argv) > 1 and sys.argv[1] == "collect":
    sys.argv += TEACHER   # probe_targets reads its mode flags from argv at import

import numpy as np
import torch

from dotasim.data.record import SF
from dotasim.env.env import Matchup
from dotasim.model.features import canon_sign, featurize
from dotasim.model.labels import ATTACK, CAST_BASE, MOVE, direction_bin, distance_bin
from dotasim.model.heroes import ACTIVE_NAMES
from dotasim.model.net import Policy, masked_log_probs
from dotasim.train.rollout import Fleet

ROWS: list[dict] = []


def encode(action, ws, team, f) -> tuple[int, int, int, int] | None:
    """Teacher Action -> (type, dir, dist, target) in the policy's label space; None if it has no label."""
    me = ws.hero_of(team)
    if action.kind == "none":
        return 0, -1, -1, -1
    if action.kind == "move":
        sg = canon_sign(team)
        dx, dy = sg * (action.x - me.x), sg * (action.y - me.y)
        return MOVE, direction_bin(dx, dy), distance_bin(math.hypot(dx, dy)), -1
    if action.kind == "attack":
        handles = [int(h) for h in f.unit_handles]
        u = next((u for u in ws.units if u.name == action.name and abs(u.x - action.x) < 1 and abs(u.y - action.y) < 1), None)
        return (ATTACK, -1, -1, handles.index(u.handle)) if u is not None and u.handle in handles else None
    if action.kind == "cast":
        names = ACTIVE_NAMES.get(me.name, ())
        return (CAST_BASE + names.index(action.name), -1, -1, -1) if action.name in names else None
    return None


async def collect(ck: Path, out: Path, cap_s: float) -> None:
    import probe_targets as pt

    class Collector(pt.Probe):
        def for_env(self, index):
            other = super().for_env(index)
            other.__class__ = Collector
            return other

        def act(self, obs):
            pre = {}
            for team, ws in obs.items():
                f = featurize(ws, team)
                h = self.states.get(team, self.net.initial_state(1))
                with torch.inference_mode():
                    logits, _ = self.net(torch.from_numpy(f.units[None]), torch.from_numpy(f.unit_mask[None]),
                                         torch.from_numpy(f.hero[None]), h)
                    lp = masked_log_probs(logits, torch.from_numpy(f.type_mask[None]))
                pre[team] = (f, h[0].numpy().copy(), lp)
            acts = super().act(obs)
            for team, ws in obs.items():
                f, h, lp = pre[team]
                lab = None
                if ws.hero_of(team) is not None and acts.get(team) is not self.policy_acts.get(team):
                    lab = encode(acts[team], ws, team, f)
                    if lab is not None and not f.type_mask[lab[0]]:
                        lab = None   # masked for the policy (e.g. dead): nothing to teach
                t, d, dist, tg = lab if lab is not None else (-1, -1, -1, -1)
                ROWS.append({"units": f.units, "mask": f.unit_mask, "hero": f.hero, "tmask": f.type_mask, "h": h,
                             "l_type": t, "l_dir": d, "l_dist": dist, "l_target": tg,
                             **{f"lp_{k}": lp[k][0].numpy().copy() for k in ("type", "dir", "dist", "target")}})
            return acts

    policy = Collector(ck, greedy=False)
    matchup = Matchup(heroes={0: SF, 5: SF}, roles={0: "controlled", 5: "valve"}, frames=policy.frames,
                      difficulty=4, cap_s=cap_s)
    await Fleet(8, matchup, policy, Path("runs/fight_distill_collect")).run(episodes_per_instance=1)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **{k: np.stack([r[k] for r in ROWS]) for k in ROWS[0]})
    taught = np.array([r["l_type"] for r in ROWS])
    print(f"{len(ROWS)} decisions, {int((taught >= 0).sum())} taught "
          f"(none {int((taught == 0).sum())}, move {int((taught == MOVE).sum())}, attack {int((taught == ATTACK).sum())}, "
          f"cast {int((taught >= CAST_BASE).sum())}) -> {out}")


def train(ck_path: Path, data: list[Path], out: Path, steps: int) -> None:
    torch.manual_seed(0)
    ck = torch.load(ck_path, map_location="cpu")
    net = Policy()
    net.load_state_dict(ck["state_dict"])
    parts = [np.load(p) for p in data]
    d = {k: torch.from_numpy(np.concatenate([p[k] for p in parts])) for k in parts[0].files}
    taught = d["l_type"] >= 0
    t_idx, o_idx = torch.nonzero(taught).squeeze(1), torch.nonzero(~taught).squeeze(1)
    c_idx = torch.nonzero(d["l_type"] >= CAST_BASE).squeeze(1)   # ~2% of taught: oversampled to a quarter of each batch
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    kl = lambda new, old: (old.exp() * (old - new)).masked_fill(old.isinf(), 0).sum(-1).mean()

    def batch(idx):
        logits, _ = net(d["units"][idx], d["mask"][idx], d["hero"][idx], d["h"][idx])
        return masked_log_probs(logits, d["tmask"][idx])

    for step in range(steps + 1):
        bt = (torch.cat([t_idx[torch.randint(len(t_idx), (96,))], c_idx[torch.randint(len(c_idx), (32,))]]) if len(c_idx)
              else t_idx[torch.randint(len(t_idx), (128,))])   # a teacher without casts (flee)
        bo = o_idx[torch.randint(len(o_idx), (256,))]
        lp_t, lp_o = batch(bt), batch(bo)
        ty = d["l_type"][bt]
        logp = lp_t["type"].gather(1, ty.unsqueeze(1)).squeeze(1)
        mv, at = ty == MOVE, ty == ATTACK
        if mv.any():
            logp = logp + torch.where(mv, lp_t["dir"].gather(1, d["l_dir"][bt].clamp(min=0).unsqueeze(1)).squeeze(1)
                                      + lp_t["dist"].gather(1, d["l_dist"][bt].clamp(min=0).unsqueeze(1)).squeeze(1), 0.0)
        if at.any():
            logp = logp + torch.where(at, lp_t["target"].gather(1, d["l_target"][bt].clamp(min=0).unsqueeze(1)).squeeze(1), 0.0)
        loss_ce = -logp.mean()
        loss_kl = sum(kl(lp_o[k], d[f"lp_{k}"][bo]) for k in ("type", "dir", "dist", "target"))
        loss = loss_ce + 5.0 * loss_kl
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if step % 50 == 0:
            cast = ty >= CAST_BASE
            pc = lp_t["type"].gather(1, ty.unsqueeze(1)).squeeze(1).exp()
            print(f"step {step}: p(teacher type) {pc.mean():.3f} (cast {pc[cast].mean() if cast.any() else float('nan'):.3f})"
                  f"  ce {loss_ce:.3f}  kl(other) {loss_kl:.4f}", flush=True)
    for name, dd in [("train", d)] + [(f"held-out {p}", {k: torch.from_numpy(v) for k, v in np.load(p).items()})
                                       for p in filter(None, [os.environ.get("HOLDOUT")])]:
        ti = torch.nonzero(dd["l_type"] >= 0).squeeze(1)
        with torch.no_grad():   # over every taught row, not one batch
            pc = torch.cat([masked_log_probs(net(dd["units"][i], dd["mask"][i], dd["hero"][i], dd["h"][i])[0], dd["tmask"][i])
                            ["type"].gather(1, dd["l_type"][i].unsqueeze(1)).squeeze(1).exp() for i in ti.split(512)])
        is_c = dd["l_type"][ti] >= CAST_BASE
        print(f"final ({name}) p(teacher type) {pc.mean():.3f}, on casts {pc[is_c].mean():.3f} ({int(is_c.sum())} casts)")
    ck["state_dict"] = net.state_dict()
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ck, out)
    print(f"wrote {out} ({len(t_idx)} taught of {len(taught)} decisions)")


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if x not in TEACHER]
    if a[0] == "collect":
        asyncio.run(collect(Path(a[1]), Path(a[2]), float(a[3]) if len(a) > 3 else 600.0))
    else:
        train(Path(a[1]), [Path(p) for p in a[2].split(",")], Path(a[3]), int(a[4]) if len(a) > 4 else 400)
