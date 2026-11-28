"""Collect every stage-1 run's waves and evals into one JSON for the results page.
Usage: python scripts/results_json.py <out.json> [run ...]  (default: the st1_* runs in order)"""
import json
import sys
from pathlib import Path

RUNS = ["st1_v2", "st1_v2b", "st1_v3", "st1_v4", "st1_v5", "st1_v5w", "st1_v6", "st1_v2c", "st1_v7", "st1_v8",
        "st1_v8b", "st1_v8r", "st1_v8c", "st1_v8d", "st2_d2", "st2_d3", "st2_d4", "st2_d4b", "st2_d4c", "st1_abl", "st2_dn", "st2_dn2", "st2_hold", "st2_hold2", "st3_a", "st3_b", "st3_c", "st2_deny", "st2_deny2", "st3_d"]
KEEP = ("iteration", "mean_last_hits", "mean_return", "entropy", "kl_anchor", "approx_kl", "mean_denies")


def run_data(name: str) -> dict | None:
    d = Path("runs") / name
    if not (d / "log.jsonl").exists():
        return None
    cfg = json.loads((d / "config.json").read_text()) if (d / "config.json").exists() else {}
    waves = [{k: r.get(k) for k in KEEP} for r in (json.loads(l) for l in (d / "log.jsonl").read_text().splitlines() if l.strip())
             if "mean_last_hits" in r]
    evals = {}
    for e in sorted(d.glob("eval_it*_*")):
        f = e / "eval.json"
        if f.exists():
            g = json.load(open(f))["games"]
            evals[e.name[5:]] = {"last_hits": sorted(x["last_hits"] for x in g), "deaths": sum(x["deaths"] for x in g),
                                 "level1": sum(1 for x in g if x["level"] == 1), "valve": sorted(x["valve_last_hits"] for x in g)}
    ppo = cfg.get("ppo", {})
    return {"name": name, "init": str(cfg.get("init", "")).split("/")[-2] if cfg.get("init") else "", "git": cfg.get("git"),
            "started": cfg.get("started"), "lam": ppo.get("lam", 0.95), "lr": ppo.get("lr"), "ent_coef": ppo.get("ent_coef"),
            "level": cfg.get("reward", {}).get("level", "integer"), "w_hp": cfg.get("reward", {}).get("W_HP"),
            "waves": waves, "evals": evals}


if __name__ == "__main__":
    out = Path(sys.argv[1])
    names = sys.argv[2:] or RUNS
    data = [r for r in (run_data(n) for n in names) if r]
    out.write_text(json.dumps(data))
    print(out, len(data), "runs", sum(len(r["waves"]) for r in data), "waves")
