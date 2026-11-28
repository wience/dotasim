"""Flatten the stage-1 runs into two CSVs for the results page: waves.csv (one row per iteration) and evals.csv
(one row per eval game). Usage: python scripts/results_csv.py <out_dir> [run ...]"""
import csv
import json
import sys
from pathlib import Path

from results_json import RUNS, run_data

NOTES = {"st1_v2": "v3 clone, first run that did not collapse", "st1_v2b": "st1_v2 continued", "st1_v3": "lr 3e-4, 4 epochs",
         "st1_v4": "v4 clone, collapsed", "st1_v5": "v4 clone, collapsed", "st1_v5w": "value warm-up 5, collapsed",
         "st1_v6": "hp shaping off, collapsed", "st1_v2c": "v3 control replicate, drifted", "st1_v7": "fractional level, collapsed",
         "st1_v8": "lambda 0.995: first v4 survivor", "st1_v8b": "st1_v8 continued", "st1_v8r": "st1_v8 replicate (stopped by hand)",
         "st1_v8c": "st1_v8b continued", "st1_v8d": "st1_v8c continued",
         "st2_d2": "stage 2: vs medium bot", "st2_d3": "stage 2: vs hard bot", "st2_d4": "stage 2: vs unfair bot (stopped by hand at 28)", "st2_d4b": "st2_d4 continued vs unfair", "st2_d4c": "st2_d4b continued vs unfair",
         "st1_abl": "lambda alone (integer level), 12 it", "st2_dn": "deny weight 0.15, Lua fix", "st2_dn2": "deny weight 0.15, continued",
         "st2_hold": "attack hold + deny weight 0.15", "st2_hold2": "st2_hold continued", "st3_a": "stage 3 self-play", "st3_b": "st3_a continued (stopped at 4)", "st3_c": "self-play from st2_hold2",
         "st2_deny": "deny feature + distilled denies, weight 0.15", "st2_deny2": "st2_deny continued", "st3_d": "self-play from st2_deny2"}

if __name__ == "__main__":
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    runs = [r for r in (run_data(n) for n in (sys.argv[2:] or RUNS)) if r]
    with open(out / "waves.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["run", "note", "init", "lam", "level_term", "iteration", "last_hits", "mean_return", "entropy", "kl_anchor", "denies"])
        for r in runs:
            for x in r["waves"]:
                w.writerow([r["name"], NOTES.get(r["name"], ""), r["init"], r["lam"], "fractional" if str(r["level"]).startswith("fractional") else "integer",
                            x["iteration"], x["mean_last_hits"], x["mean_return"], round(x["entropy"], 4) if x["entropy"] is not None else "",
                            round(x["kl_anchor"], 4) if x["kl_anchor"] is not None else "", x["mean_denies"]])
    with open(out / "evals.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["run", "note", "lam", "iteration", "opponent", "game", "last_hits", "valve_last_hits", "deaths", "level1_games"])
        for r in runs:
            for key, e in r["evals"].items():
                it, opp = key.split("_"); it = int(it[2:])
                for i, (lh, v) in enumerate(zip(e["last_hits"], e["valve"])):
                    w.writerow([r["name"], NOTES.get(r["name"], ""), r["lam"], it, opp, i, lh, v, e["deaths"], e["level1"]])
    print(out, sum(len(r["waves"]) for r in runs), "wave rows", sum(len(e["last_hits"]) for r in runs for e in r["evals"].values()), "eval rows")
