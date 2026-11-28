"""Teach a checkpoint to deny, then hand it to RL. The trained policies attack a deniable creep on about 2% of the
decisions where one exists (the clone too), while forcing that attack yields about 8 denies a game and no loss of
last hits (scripts/probe_targets.py force=1, 2026-11-29). PPO never samples the move often enough to learn it.

collect: play sampled games where the policy runs but every deniable creep (feature 18) is attacked; store each
         decision's inputs (features + GRU state), the original log-probs, and the deny target if there is one.
train:   cross-entropy towards (attack, that creep) on the deny decisions, KL to the original on every decision.
Usage (WSL):
  python scripts/deny_distill.py collect <checkpoint> <out.npz> [games]
  python scripts/deny_distill.py train <checkpoint> <data.npz> <out.pt> [steps]"""
import asyncio
import math
import sys
from pathlib import Path

import numpy as np
import torch

from dotasim.data.record import SF
from dotasim.env.channel import Action
from dotasim.env.env import Matchup
from dotasim.model.features import featurize
from dotasim.model.labels import ATTACK
from dotasim.model.net import Policy, masked_log_probs
from dotasim.train.policy import NetPolicy
from dotasim.train.rollout import Fleet

ROWS: list[dict] = []


class Collector(NetPolicy):
    def for_env(self, index):
        other = object.__new__(Collector)
        other.__dict__.update(self.__dict__)
        other.states = {}
        return other

    def act(self, obs):
        out = {}
        for team, ws in obs.items():
            me = ws.hero_of(team)
            f = featurize(ws, team)
            h = self.states.get(team, self.net.initial_state(1))
            with torch.inference_mode():
                logits, h1 = self.net(torch.from_numpy(f.units[None]), torch.from_numpy(f.unit_mask[None]),
                                      torch.from_numpy(f.hero[None]), h)
                lp = masked_log_probs(logits, torch.from_numpy(f.type_mask[None]))
            deny = np.nonzero(f.unit_mask & (f.units[:, 18] == 1) & (f.units[:, 7] < 0.6))[0]   # within 900
            target = int(deny[np.argmin(f.units[deny, 11])]) if len(deny) and me is not None and me.alive else -1
            ROWS.append({"units": f.units, "mask": f.unit_mask, "hero": f.hero, "tmask": f.type_mask,
                         "h": h[0].numpy().copy(), "target": target,
                         **{f"lp_{k}": lp[k][0].numpy().copy() for k in ("type", "dir", "dist", "target")}})
            self.states[team] = h1
            if target >= 0:
                handle = int(f.unit_handles[target])
                u = next((u for u in ws.units if u.handle == handle), None)
                out[team] = Action("attack", u.x, u.y, u.name) if u else Action()
            else:
                out[team] = self._to_action(ws, team, f, self._sample(lp))
        return out

    def _sample(self, lp):
        return {k: int(torch.multinomial(lp[k][0].exp(), 1)) for k in ("type", "dir", "dist", "target")}


async def collect(ck: Path, out: Path, games: int) -> None:
    policy = Collector(ck, greedy=False)
    n = min(games, 8)
    matchup = Matchup(heroes={0: SF, 5: SF}, roles={0: "controlled", 5: "valve"}, frames=policy.frames,
                      difficulty=4, cap_s=300)
    await Fleet(n, matchup, policy, Path("runs/deny_distill_collect")).run(episodes_per_instance=math.ceil(games / n))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **{k: np.stack([r[k] for r in ROWS]) for k in ROWS[0]})
    print(f"{len(ROWS)} decisions, {sum(r['target'] >= 0 for r in ROWS)} with a deny target -> {out}")


def train(ck_path: Path, data: Path, out: Path, steps: int) -> None:
    torch.manual_seed(0)
    ck = torch.load(ck_path, map_location="cpu")
    net = Policy()
    net.load_state_dict(ck["state_dict"])
    d = {k: torch.from_numpy(v) for k, v in np.load(data).items()}
    n = len(d["target"])
    is_deny = d["target"] >= 0
    deny_idx, other_idx = torch.nonzero(is_deny).squeeze(1), torch.nonzero(~is_deny).squeeze(1)
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    kl = lambda new, old: (old.exp() * (old - new)).masked_fill(old.isinf(), 0).sum(-1).mean()

    def batch(idx):
        logits, _ = net(d["units"][idx], d["mask"][idx], d["hero"][idx], d["h"][idx])
        return masked_log_probs(logits, d["tmask"][idx])

    for step in range(steps + 1):
        bd = deny_idx[torch.randint(len(deny_idx), (128,))]
        bo = other_idx[torch.randint(len(other_idx), (256,))]
        lp_d, lp_o = batch(bd), batch(bo)
        t = d["target"][bd]
        logp_deny = lp_d["type"][:, ATTACK] + lp_d["target"].gather(1, t.unsqueeze(1)).squeeze(1)
        loss_ce = -logp_deny.mean()
        loss_kl = sum(kl(lp_o[k], d[f"lp_{k}"][bo]) for k in ("type", "dir", "dist", "target"))
        loss = loss_ce + 5.0 * loss_kl
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if step % 50 == 0:
            print(f"step {step}: p(deny | deny state) {logp_deny.exp().mean():.3f}  kl(other) {loss_kl:.4f}", flush=True)
    ck["state_dict"] = net.state_dict()
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ck, out)
    print(f"wrote {out} ({n} decisions, {len(deny_idx)} deny)")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "collect":
        asyncio.run(collect(Path(a[1]), Path(a[2]), int(a[3]) if len(a) > 3 else 16))
    else:
        train(Path(a[1]), Path(a[2]), Path(a[3]), int(a[4]) if len(a) > 4 else 400)
