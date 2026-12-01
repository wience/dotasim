# Experiment log

One entry per run. Newest at the bottom. Numbers come from the run's `status.json` or the CLI's printed totals.

## 2026-10-22 Phase 1 fleet baseline

Setup: 12 headless Linux servers in WSL2 (Ubuntu 26.04, 16 GB allotted), Dota 2 build 6965, mode 21, Shadow Fiend mirror, both heroes Valve default AI (difficulty cvar 4), host_timescale 10, 10 frames per worldstate, 600 game-second cap, no policy inference.

Command: `python -m dotasim.train.rollout --instances 12 --episodes 1 --policy valve --run runs/phase1-baseline`

| metric | value |
|---|---|
| episodes | 12 (all reached the 600 s cap) |
| worldstate steps | 24,421 |
| wall time | 112.8 s (includes staggered launch, 3 s apart) |
| games per hour | 383 |
| aggregate speed | about 72x real time (24,421 steps x 0.333 s / 112.8 s) |
| per instance | about 6 to 8x real time while all 12 run; 10x alone |
| Lua timeouts | 0 |
| errors | 0 |

Observations:
- A Valve-vs-Valve SF mirror rarely ends inside 10 game minutes; in a 30-minute run it ended 1-1 at exactly 30:00, which looks like a mode 21 time limit.
- At POST_GAME the server stops streaming worldstates and keeps the socket open for a few seconds before closing. The env detects the end from the console log.
- Memory: 12 instances fit in the default 16 GB WSL2 allotment with about 2 GB spare after map loads. No `.wslconfig` change was needed.
- Random-policy inference (two instances, 200 steps each): p95 under 0.01 ms. The per-decision budget at 10x and 10 frames is 33 ms, so a 3M-parameter CPU forward pass has room; batching across instances stays deferred.

Verdict: harness exit criteria met. Decision interval, batching and a real model are phase 2 questions.

Rerun with SourceTV recording on every instance (the shipped default after the live-view work, `runs/phase1-baseline-tv`): 12 episodes, 24,773 steps, 132.6 s wall, 326 games per hour, about 62x aggregate, 0 Lua timeouts. Recording costs roughly 15% throughput and writes about 8 MB per 10-minute game into `~/dota2/game/dota/replays/`; a retention policy is a phase 3 item before thousand-episode runs.

![Fleet status page during a two-instance random-policy run](img/phase1-status-page.jpg)

## 2026-10-22 Live view: spectating a WSL2 server from the Windows client

Goal: watch a running training game with the real client instead of the canvas minimap.

| attempt | server flags | client | result |
|---|---|---|---|
| direct connect | `+sv_lan 1`, no lobby | `+connect 172.21.211.69:27015` | handshake completes, server rejects with `NETWORK_DISCONNECT_REJECT_NOLOBBY` |
| SourceTV | `+tv_enable 1 +tv_port 28000 +tv_delay 0` | `+connect 172.21.211.69:28000` | connects, reaches level load, dropped with `NETWORK_DISCONNECT_BADRELAYPASSWORD` |
| SourceTV + password | above plus `+tv_password dotasim +tv_relaypassword dotasim` | `+password dotasim +connect ...:28000` | connects, dropped with `NETWORK_DISCONNECT_INVALID` |

Networking between the Windows client and the WSL2 server works (challenge and connect exchanged on UDP 27015 and 28000, no firewall change needed). The rejection is the game's lobby and TV policy, not the network. Time-boxed to three attempts; live spectating is deferred. The canvas minimap on the status page stays the live view, and a Windows instance launched without `-dedicated` is the rendered debugging option.

SourceTV auto-recording works on the dedicated server: `~/dota2/game/dota/replays/auto-<date>-start-Dota_2.dem` (about 7 MB for 2 minutes at 10x). The server keeps `+tv_enable 1 +tv_autorecord 1 +tv_delay 0 +tv_port 28000+i`; the TV password flags were dropped.

Replay playback verified: copying the server's `.dem` into the Windows client's `game/dota/replays/` and launching with `+playdemo replays/<file>.dem` plays it with the real UI (reached PRE_GAME in the client log). That is the "watch what it learned" path for the writeup.

## 2026-10-23 Phase 2 dataset: sf_mirror_v1

Valve unfair vs Valve unfair, Shadow Fiend mirror, mode 21, 5 frames per worldstate (0.167 s), 600 s cap, both teams' views recorded with observer stats (last hits, denies, gold, net worth, level per hero).

| metric | value |
|---|---|
| games | 24 requested, 23 recorded (1 lost to a dropped stream) |
| files | 46 (one per team per game) |
| steps | 180,502 |
| size | 1.4 GB raw zlib-compressed worldstates |
| recording wall | 7.6 min on 8 instances (188 games/h) |

Lesson: recording on 12 instances at 5 frames with both teams watched dropped most streams. The game closes a worldstate socket the moment its reader stalls, and the episode-end save (recompressing 40 MB on the event loop) stalled every other instance for seconds. Per-frame zlib in a thread pool and plain `np.savez` in a worker fixed it.

Label mix over the first four episodes (Valve SF): none 34%, move 58%, attack 8%, casts under 1%. The Valve bot's current order is `MOVE_TO_TARGET` more often than `MOVE_TO_POSITION`; both label as moves from displacement.

## 2026-10-23 Phase 2 cloning: bc_v1

Trained on sf_mirror_v1 (46 episode files, 179,754 labeled steps), 12 epochs, batch 32 windows of 32 steps, lr 3e-4, 8 CPU threads: 100.7 min.

| metric | value |
|---|---|
| type loss | 1.80 -> 0.59 |
| type accuracy (teacher-forced, whole set) | 81.0% (majority class "move" 57.1%) |
| attack-target accuracy | 95.2% |
| label mix | none 33%, move 57%, attack 9%, razes 0.4%, requiem 0 |

Live evaluation, SF vs Valve passive, 5 game-minutes, 3 games, 3 instances (`runs/eval_bc_v1_passive`, `runs/eval_random`):

| policy | median last hits | median level | deaths | Valve bot's own last hits |
|---|---|---|---|---|
| random (move/attack nearest creep) | 0 | 1 | 0 | 20 |
| bc_v1 greedy | 0 | 1 | 0 | 20 |
| bc_v1 sampled | 0 | 2 | 1 | 8 |

Verdict: **phase 2 exit (median >= 5 last hits) not met.** Offline the clone reproduces the recorded action mix per
time bucket almost exactly, so the model learned the marginals; live it fails two ways. Greedy decoding repeats one
move direction every step and the hero walks into the base cliff at (-5280, -864) and never moves again. Sampled
decoding does reach the lane sometimes (46 attack orders and a last hit in a diagnostic game) but random-walks across
the map, because single-step displacement direction labels are noisy at 0.167 s. Two fixes are queued: direction and
distance labels from the 1-second lookahead (smoother intent), and action repeat for moves. Both need a re-record of
the feature cache and a retrain (about 2 hours), so they are deferred behind the self-play run, which optimizes laning
directly through shaping and uses bc_v1 only as a prior and KL anchor. Evaluation now samples by default.

## 2026-10-23 Phase 3 self-play: first attempt stopped, loop fixed, restarted

`runs/sp_v0_buggy` (3 iterations, 12 servers, 300 s episodes): about 30k steps per iteration where two trajectories per
episode should give about 43k, and 2 to 6 outcomes recorded out of 12 games. A fresh-context review found why: after
`DotaEnv.step` became alternating per team, the collector only closed the trajectory of the team that happened to be
in the step's obs, credited each shaped reward one step late, and read the winner from a stale worldstate, so finished
games fell into the cap-bootstrap path. Fixed by holding each live team's decision as pending until that team's next
worldstate arrives, closing both teams at episode end against the newest state, bootstrapping capped episodes from
V(s_T+1), and making the post-game flag mean what it says. A new game test pins it: one self-play episode yields two
trajectories of equal length whose stored rewards equal `step_reward` over that team's consecutive worldstates.

Throughput with 12 servers and batched inference on this 8-core machine: about 3x real time per server (CPU bound by
the servers themselves; feature extraction costs 0.16 ms), 18 ms per batched decision, an iteration of twelve 5-minute
games in 60 to 80 s of rollout plus about 75 s of PPO update (2 epochs, minibatch 64).

`runs/sp_v1` restarted from `bc_v1` with the fixed loop: 80 iterations, eval every 10 (6 games vs unfair, 6 vs passive).

Two more restarts before the run was sound. First: the killed run's servers were still shutting down when the next
run launched, so the first wave collided on ports for five iterations (`runs/sp_v1_dirtystart`). Second: with the live
policy on 8 torch threads next to 12 servers on 16 logical CPUs, a batched decision took 200 to 660 ms instead of 18,
every Lua wait timed out, the game clock crawled at 0.1x and the server ended games while still in pre-game
(`runs/sp_v1_threads8`). Rollouts now use 4 threads and the update 8. The clean run (`runs/sp_v1`): iteration 2 =
42,876 steps, 24 trajectories, 4.0x per server, 16.9 ms per decision, 0.2% Lua timeouts, 0 errors.

Two further collapse mechanisms found and fixed in the same hour (each cost a restart; `runs/sp_v1_contaminated`,
`runs/sp_v1` first four iterations): (a) a server exiting from the previous iteration writes its POST_GAME line into
the console log the new server of the same index just truncated, so the new instance believed its game had ended at
the first stream hiccup; the instance now ignores post-game lines seen before its own Lua handshake, and the loop
waits for every old server to exit before launching or evaluating; (b) the first servers of a wave were stepping
while the other nine loaded maps, got starved past the 5 s read timeout and lost their episodes; the fleet now waits
for the whole wave to reach pre-game before the first step, and the read timeout is 15 s. `runs/sp_v2` continues
from the fourth sp_v1 checkpoint (three clean iterations) with all guards.

And a third (`runs/sp_v2`, iterations 4 and 5): the replay pruner kept the newest 30 demos, twelve servers write
one per episode, so from the fourth iteration each launch deleted the oldest demos, among them recordings that servers
launched seconds earlier in the same wave were still writing, and the server ends a game whose recording vanishes. Those
iterations showed about 2,000 steps, no errors and games "ending" in pre-game. The pruner now leaves any demo modified
in the last ten minutes alone. `runs/sp_v3` continues from the sixth sp_v2 checkpoint.

Correction: the iteration-4/5/7 collapses were not the pruner (the fix above is still right, but `runs/sp_v3` collapsed
at the same iterations with it). The league's seeded sampler assigns the same matchup kinds every run, and the real
cause was mixing kinds within a wave: every server's reset rewrites the shared `bots/config.lua`, so servers launched
after a "valve" reset got a team 3 controlled in Lua that Python never fed, and those games stalled. The spec said one
kind per wave; the loop now samples one league kind per iteration. `runs/sp_v4` continues from the seventh sp_v3
checkpoint.

## 2026-10-23 Phase 3 self-play: sp_v4 (stopped at the user's request)

`runs/sp_v4`, 12 servers, 300 s episodes, one league kind per wave, continuing from sp_v3. Iterations 1 to 5 are the
first fully healthy self-play iterations of the project: 26,700 to 36,000 steps each, all 24 trajectories, 3.7 to
4.2x per server, 16 to 23 ms per batched decision, 31 to 52 Lua timeouts per iteration (about 0.1%), zero errors.
Value loss fell from 0.0061 to 0.0041, KL to the anchor rose from 0.017 to 0.042, entropy 0.35 to 0.39. Every game
was a draw: in 5-minute episodes two Shadow Fiend clones that barely lane do not kill each other or a tower.
Iterations 6 to 9 ran while a game (Deadlock) was played on the same machine: decisions took 350 to 935 ms, Lua
timeouts jumped and the game clock fell to 0.1x; those updates are on little data. The run was stopped at iteration 9.
No evaluation was reached (first scheduled at iteration 10). Best clean checkpoint: `runs/sp_v4/pool/it0005.pt`;
latest: `runs/sp_v4/policy.pt`.

Phase 3 exit (50% vs unfair) not met; the loop is correct and measured, the agent has had about 25 clean minutes of
self-play in total. Resume with `--init runs/sp_v4/pool/it0005.pt` on an idle machine.

## 2026-10-23 Phase 2 retry: bc_v2 (lookahead labels, stateful BC)

Two changes against the live failure of bc_v1, both from the phase 2 diagnosis and the review's train/serve skew point:

- Move labels now take direction and distance from the displacement 6 steps (1 s) ahead; below 100 units is "none",
  above 1500 (respawn, teleport) is "none". Measured on one episode the gain is small: consecutive move steps share a
  direction bin 77% of the time versus 75% with single-step labels, and the move share drops from 71% to 58% (idle
  jitter stops counting as walking). So the "noisy labels" half of the diagnosis was overstated.
- The trainer carries the GRU state across an episode's windows (episodes as 16 parallel streams, state detached
  between 32-step windows). bc_v1 trained every window from the zero state and then served thousands of steps from one
  carried state; the states it saw live were ones it had never been trained on. This is the stronger candidate.

Feature cache: `data/sf_mirror_v1/cache_f5_v2` (label version in the name).

Training speed: bc_v1's 8.4 min per epoch was disk time, not compute. `np.load` on an npz is lazy and every window
access re-read whole arrays from `/mnt/c`; the process sat in disk wait at 30% of one core. Holding the 559 MB cache
in RAM makes an epoch 142 s on 8 threads (3.5x), so bc_v2's 8 epochs take 20 minutes, not 100.

bc_v2 result (8 epochs, 19 min, 2,269 updates): type accuracy 73% vs a 60% majority rate (labels changed, so not
comparable with bc_v1's 81%), attack-target accuracy 91%.

Live evaluation, SF vs Valve passive, 5 game-minutes, 3 games (`runs/eval_bc_v2_passive`):

| policy | last hits per game | median | median level | deaths |
|---|---|---|---|---|
| random | 0, 0, 0 | 0 | 1 | 0 |
| bc_v1 sampled | 0, 0, 0 | 0 | 2 | 1 |
| bc_v2 sampled | 3, 4, 6 | **4** | 4 | 1 |

Verdict: the clone lanes. Median 4 is one short of the phase 2 exit (5), so the xfail stays with an updated reason,
but this is the first live sign the pipeline works end to end. Given that the label change barely moved consistency,
the GRU train/serve skew was the main cause of bc_v1's failure. Self-play restarts from bc_v2 as `runs/sp_v5`.
Open: 50 to 170 Lua attack mismatches per game (attack orders on units the Lua side could not find), worth a look.

## 2026-10-25 Phase 3: sp_v5 from bc_v2, and two findings on the way

First launch (right after a WSL restart, cold page cache): iterations 1 and 2 ended every game about 10 s before
the horn with 5k to 10k steps, decisions at 220 to 500 ms. Stopped, discarded. Added `info["end"]` (cap,
post_game_state, post_game_log, stream_timeout, stream_eof) and an `ends` count per iteration in the log so this is
never a guess again. The relaunch was healthy from iteration 1: 40,744 steps, 24 trajectories, 50 timeouts,
7.2 last hits per game (the clone alone gets 4 vs passive bots).

Every one of those 12 games ended `post_game_log`, yet all were recorded as draws. The eval files explain it: every
finished game had exactly one death (ended at 89, 120, 187, 198 s), so on this build the 1v1 ends at the first hero
death, while `winner()` demanded two kills. That is why sp_v4 was "all draws" too: the loss signal never reached PPO.
Fixed: fewer deaths wins once the game has ended (a death to the tower credits no kill), tower rule as fallback.
sp_v5 restarted from bc_v2 with the fix; log at `runs/sp_v5/log.jsonl`, eval every 5 iterations.

Relaunch with the fix: iteration 1 44,418 steps, 26 ms decisions, ends 6 by death and 6 at the cap, outcomes 3 wins
9 draws 0 losses from team 2's view; iteration 2 similar (7 by death, 1 win). Open: half of the death-ended games
still resolve as draws, so the last worldstate before the stream closes sometimes predates the death counter; the
console log's kill line would be the reliable source.

Correction, same day: "first death ends the game" was wrong. Captured console logs at the moment of POST_GAME show the
engine ending the 1v1 by destroying the loser's fort (`Building: npc_dota_badguys_fort destroyed at 190.43`), at
190 to 264 s, sometimes with the kill counts still 1-1 in the last worldstate the stream delivered: the stream stops
before the final state, so any winner read from the worldstate is unreliable. The console line is now the winner
source (`Instance.winner`, `info["winner"]`), with the worldstate rule as a fallback. sp_v6 (one iteration, draws
again) discarded; sp_v7 restarted from bc_v2. Every finished episode's console tail is kept under
`runs/<run>/run/end_logs/` from now on.

sp_v7 (fort-line winner): iteration 1 46,047 steps, 4 games finished, outcomes 2 wins 2 losses 8 draws; iteration 2
41,413 steps, 10 finished, 7 wins 3 losses 2 draws (team 2's view). Wins plus losses equal finished games for the first
time, so the terminal reward reaches PPO from here on. Mean last hits per self-play game 8.6 then 6.0 (shorter games
once fights start). Eval every 5 iterations; log at `runs/sp_v7/log.jsonl`.

sp_v7 iteration 10 eval (6 games each): vs passive median 10 last hits, level 4, 0 deaths, all draws; vs unfair
median 8.5 last hits, level 5, 0 deaths, all draws. Iteration 5 had 3.5 and 3.0 with a death in every game. The
agent stopped diving the tower and farms more than the clone (4). Self-play last hits per game 4.1 (it 5) to 7.9
(it 10) with more games reaching the cap. Phase 2's bar (5) is passed by the RL policy; phase 3's (50% vs unfair) is
not: no kills yet, every eval game a draw. Anomaly: iterations 1 to 10 were all "self" waves (pool and Valve never
drawn), checked next.

Anomaly explained: the league drew opponents from `random.Random(0)`, and that sequence has no Valve wave until
iteration 36 and its first pool wave at 13. sp_v7 keeps that sequence; the default seed is now fresh entropy.

sp_v7 iterations 15 and 20: eval vs passive 8.5 then 0 last hits, level 4 then 1; vs unfair 6.5 then 0.5. By
iteration 20 the agent stays in the fountain: 10 of 12 self-play games reach the cap with no death. Cause: the
potential was mine minus the enemy's on every term, which is zero-sum in self-play, so mutual idling scores like mutual
farming while a death costs 1.5. Decision (one change): own last hits, denies, level and net worth in absolute terms,
hp difference kept. Golden trace regenerated. sp_v8 from bc_v2.

sp_v8 (absolute own-progress shaping) iteration 5: all 12 self-play games decided by a fight, 6 wins 6 losses from
team 2's view (balanced for the first time), mean return 0.16 and rising; eval vs passive median 8 last hits, level 4,
3 of 6 games without a death; vs unfair 3.5 last hits, no wins. Same point in sp_v7: 3.5 and 3.0 with a death in
every game. Decision point for the shaping change: iteration 20 (where sp_v7 had collapsed to idling).

## 2026-10-25 Game-side waste (one server, 90 s games, bc_v2 both sides)

| setting | dota2 mean CPU% | wall for the episode |
|---|---|---|
| SourceTV recording on (the default so far) | 85 | 28.6 s |
| SourceTV off | 56 | 31.5 s |

A third of a server's CPU went to recording replays nobody watched during training. Self-play rollouts now launch
with `tv=False`; evaluation games keep recording so they can be watched. Launching without `-fill_with_bots`
produced no game at all (empty console log, three failed resets); the eight fillers stay for now.

## 2026-10-25 GPU learner (RX 9070 XT, ROCm 7.2 under WSL2, Ubuntu 26.04)

Adrenalin 26.1.1 on Windows, `amdgpu-install --usecase=wsl,rocm --no-dkms` from the 24.04 repo (works on 26.04),
AMD's torch 2.9.1+rocm7.2 wheels in a second venv (`scripts/setup_rocm_wsl.sh`, `scripts/wsl_rocm.sh`).
`scripts/bench_ppo.py`: one PPO update on 1,400 synthetic windows of 32 steps (a real iteration's size), 2 epochs,
minibatch 64: **19.7 s on the GPU** against about 150 s on 8 CPU threads. Rollouts stay on the CPU copy of the
network (`--device cuda` copies weights to the learner before the update and back after).

Also today: the evaluator plays half its games on each side (verified: one game as Radiant, one as Dire, stats
collected for both), and the league alternates the live side against pool and Valve opponents. Launching without
filler bots is a dead end (the server idles with zero players).

Cold-WSL waves, explained: the two early-ending first waves (sp_v5's first launch and sp_v9's) both came right after
the WSL VM had restarted (it shuts down after a minute with no process, and the first launch boots it again with an
empty page cache). Twelve servers then load the game from disk at once, the bots stall, the server marks them
disconnected and quits "after game" while still in pre-game (end logs: `DOTA_LEAVER_DISCONNECTED`,
`QuitServer called with reason: Terminating after game`). It heals by the third wave. The loop now skips the PPO
update on any wave with fewer than 1,000 steps per server and logs it as a cold wave.

GPU learner, second finding: a process that has initialised ROCm burns about two cores while idle (190% of a core
measured over 10 s, unchanged by HSA_ENABLE_INTERRUPT and the other usual knobs) and its own CPU inference slows from
8 ms to 100 ms per 12-game batch. Running rollouts in that process starved the servers: both sp_v9 launches died in
pre-game exactly like a cold wave (the "cold WSL" story above was at most half right). Fix: the update runs in a
separate short-lived process (`dotasim/train/gpu_learner.py`, `--learner-python ~/dotasim-rocm-venv/bin/python`);
the rollout process never touches ROCm. Checked on synthetic windows: two updates in 28.8 s including process start.

## 2026-10-25 sp_v9: GPU learner in its own process, replays off, sides alternating

From `runs/sp_v8/policy.pt` (iteration 7). Iteration 1: 39,845 steps, 17 ms per 12-game decision, 5.1x per server
(3.3 to 3.9x in sp_v8 with replays on), GPU update 18.6 s including the subprocess start (about 150 s on the CPU).
An iteration is now about 95 s instead of 230. Iteration 2 drew a Valve wave: 0 wins, 4 draws, 8 losses vs unfair,
mean return -0.39, the baseline to beat.

sp_v9 iterations 5 to 10: eval vs passive 2.5 then 0 last hits, level 2 then 1; vs unfair 1.5 then 0. Self waves
all stalemates by iteration 8, mean return -0.1 to -0.2. Same collapse as sp_v7, now with absolute own-progress
terms, and sp_v7 had no Valve waves, so the Valve beatings are not the cause. The remaining common factor is the hp
difference at W_HP 0.5 next to the terminal -1: farming's whole 5-minute payoff (about 0.5) is one death's cost, so
avoidance wins. Pre-registered change applied: W_HP 0.1, nothing else. sp_v10 from `runs/sp_v8/policy.pt`.

Retrospective from the logs (opponent kind per iteration, decided self-play games by side):

| run | decided self games Radiant / Dire | kind sequence and self-wave last hits |
|---|---|---|
| sp_v7 | 51 / 82 | self only until 13; last hits 8.6 -> 3.9 over 20 iterations |
| sp_v8 | 23 / 42 | self only; 7.5 -> 4.2 over 7 |
| sp_v9 | 2 / 21 | Valve waves at 2, 4, 7; self-wave last hits 5.7 (3) -> 5.0 (5) -> 3.5 (6) -> 1.5 (8) |

Two mechanisms are visible. (1) A Valve wave is a whole PPO update on twelve games that were all lost or drawn
against unfair bots, with advantages normalised within the wave: the games that hid and drew get the highest
advantages, the games that fought and died the lowest, so the update says "hide". sp_v9's decline tracks its Valve
waves. (2) Dire wins most decided mirrors (about 60 to 65% in sp_v7 and sp_v8, 21 of 23 in sp_v9): Dire's bots
think after Radiant's each tick, so Dire's snapshot already contains Radiant's order. Half of every self wave then
says "engaging as Radiant loses". Pre-registered for sp_v10 at iteration 10: if the decline follows the first Valve
wave, set P_VALVE to 0 for training (eval still measures against Valve); if Radiant's wins stay near zero, fix the
protocol; if neither and it still collapses, raise kl_coef (0.02 let the KL drift to 0.13 in ten iterations twice).
Note: `mean_return` carries a -(1-gamma) * sum(phi) drag that grows with farming; judge on last hits and level.

sp_v10 (W_HP 0.1) iterations 1 to 10: self-wave last hits held at 5 to 7 (6.9 at iteration 10; sp_v9 was at 3.2
by then), Radiant/Dire decided games roughly even after iteration 5 but nearly all caps. Valve waves at 5, 7, 8. Eval
at 10: 0 last hits and level 1 vs passive, 1.5 vs unfair, while the same policy farms 6.9 per game in self-play.
Branch 1 of the decision tree: the Valve beatings teach avoidance of Valve-like opponents specifically. P_VALVE set to
0 for training (0.8 self, 0.2 pool); evaluation still measures against Valve. sp_v11 from `runs/sp_v8/policy.pt`.

sp_v11 (no Valve waves) iterations 1 to 10: self-wave last hits 6.0 -> 4.1, caps rising to 11 of 12, decided
mirrors Radiant 13 / Dire 47. Eval at 10: 1.5 last hits vs passive (level 1.5), 0.5 vs unfair. Still drifting to
stalemate without any Valve wave, so branch 2 of the decision tree: the side asymmetry. Checking first whether the
recorded Valve-vs-Valve games show the same Dire edge (map) or not (lockstep protocol).

Side bias in the recorded Valve-vs-Valve games (`scripts/side_bias.py`, 23 games, no lockstep): Radiant 33.4 last
hits vs Dire 27.7, net worth 6,917 vs 6,551, Dire ahead in 9 of 23. The map does not favour Dire. Next discriminator:
bc_v2 against itself for 24 games (`scripts/probe_sides.py`); a Dire edge there means the lockstep protocol, a 50/50
means self-play dynamics amplify a small learned edge.

bc_v2 against itself, 24 games, 300 s cap (`scripts/probe_sides.py`): Radiant 8, Dire 3, 13 draws; 11 games
decided by a fort, 48 Lua timeouts in 73,792 steps. With a fixed policy the protocol does not favour Dire either. The
Dire dominance inside training runs (Radiant 13 / Dire 47 in sp_v11) is therefore a learned self-play dynamic, not
the lockstep order and not the map. Branch 2 closed without a protocol change.

Init check, 12 games each vs passive, 6 per side (`runs/eval_init_*`): sp_v8 iteration 5 median 2 last hits
(games 2,2,2,1,1,3 as Radiant; 2,1,5,8,6,8 as Dire), iteration 7 median 3 (3,1,3,4,7,11; 3,2,2,3,4,6). The in-run
"8" at sp_v8 iteration 5 was six games, all as Radiant, and does not reproduce: six-game medians are noise, and the
RL checkpoints are not clearly ahead of the clone (3, 4, 6 in its three games). Overnight run sp_v12 therefore starts
from bc_v2 with all three fixes (own-progress shaping, W_HP 0.1, no Valve waves), 60 iterations, evaluation every 10
with 12 games per difficulty split across sides. Pre-registered: judge the slope over six evaluation points; if
self farming is under 4 and the evaluation flat at 60, the next single change is 24 games per update.

sp_v12 (all three fixes, from bc_v2) stopped at the user's request after iteration 10. Self-wave last hits 5.2 to
7.6 across the ten waves, decided mirrors Radiant 29 / Dire 40, KL 0.13. Iteration-10 evaluation, 12 games per
difficulty, half per side: vs passive median 5 last hits, level 4, draws 42%; vs unfair median 7 last hits, level 4,
draws 58%, no wins. First evaluation above the clone's 4 on a 12-game sample, and the first above the clone against
unfair bots. Resume with `--init runs/sp_v12/policy.pt`.

## 2026-10-26 sp_v13 overnight (all three fixes, from sp_v12 iteration 10): collapsed anyway

109 iterations, 0 errors, 0 skipped, 95 s each. Self-wave last hits 5.5 to 7.8 in the first five waves, then a slide
to 0.0 by iteration 30 and 0.0 for the rest. 12-game evaluations: iteration 10 vs passive 4.5 last hits, level 3.5;
from iteration 20 on 0 last hits and level 1 against both difficulties, every game a draw or a loss. KL to the anchor
stayed low (0.08 at the end): the idle policy is close to the clone in action distribution, since the clone already
chooses "none" a third of the time. Conclusion at the time: with last hits worth 0.02 and a death -1.1, a whole game of
farming (about 0.6) is worth less than one death. Correction (2026-10-28): the reward has no death term at all; a
death costs about 0.1 through the hp difference and recovers on respawn, and every game ended at the cap, so the
terminal never entered the signal. The diagnosis was wrong; the real cause was the Dire frame (see sp_v14 below).
Next single change was still W_LH 0.15 and W_DN 0.05 (OpenAI Five's per-last-hit scale). sp_v14 from bc_v2.

## 2026-10-28 sp_v14 (W_LH 0.15, W_DN 0.05, from bc_v2): the side was the bug

60 iterations, but 24 of the waves were "cold" (every server ends in pre-game, 229 s wall each; 278 of 684 episodes,
none in sp_v12/v13) and were skipped, so only 36 updates. WSL had booted three minutes before the launch, so the
first 22 waves loaded the map from disk and hit the auto-surrender timer (see below); waves 24 and 56 were host
contention. Self-wave last hits 3.8 at the first real update, 7.7 at
iteration 46, back to 2 to 5 by 55. 12-game evaluations: iteration 30 vs passive 5 last hits, level 4; iterations 40
and 50 median 0, level 1, draws 67 to 83%, both difficulties. Per side the picture is different: across the 40 and 50
evaluations Radiant scored 3, 7, 9, 10, 5, 8, 1, 5, 12, 2, 0, 8 last hits and Dire 0, 2, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0.
The clone had the same asymmetry (Radiant 8 / Dire 3 in the mirror probe above), misread then as "no protocol bias".
Cause: features, labels and the 16 move directions are all in absolute map coordinates, so one network learns two
maps and the Dire half never learned the lane; self-play then punishes the weak side until it hides, which drags the
mean to 0. Fix (commit 07945ce): Dire's world is rotated 180 degrees about the mid towers' midpoint (-430, -390) in
featurize, label and move decoding (`canon_sign`), cache v3, test `test_dire_sees_the_canonical_frame`. Also new:
last hits per side in the log and dashboard, and the whole console log is kept for any episode that dies in pre-game.
Next: retrain the clone (bc_v3), gate on Radiant and Dire farming alike in the mirror probe, then a curriculum
(stage 1 PPO vs passive Valve, gate 20 last hits per side; stage 2 vs easy to unfair; stage 3 self-play with 20%
Valve waves and 10-minute games) instead of self-play from a 4-last-hit clone.

## 2026-10-28 cold waves reproduced: the auto-surrender timer

`scripts/probe_slow.py` (two servers, the clone on both sides, 0.3 s of sleep per decision so the game runs at about
0.5x) with the old `+dota_auto_surrender_all_disconnected_timeout 180`: both games end in pre-game at dota_time -40
after 200 s wall, exactly the sp_v14 pattern (229 s waves, 278 of 684 episodes). The full console log says it
outright: `UpdateAutomaticSurrender: Most recent network communication from a player was 183.2 seconds ago`, then
`Terminating after game`. No human ever connects to these servers, so the timer counts from launch; a wave that
spends 180 s of wall clock before the horn (map loads after a WSL restart, CPU contention from a busy host, a slow
policy) is killed. Default is now 3600 (`DOTASIM_SURRENDER_S`); Python ends episodes at the cap anyway. The clone's
slow waves in sp_v14 (speed 0.8 to 1.3x, decisions 50 to 90 ms instead of 21) were host contention: 12 servers plus
Python saturate the 16 threads, and SignalRGB alone used a full core for hours.

## 2026-10-28 fleet size: 8 servers beat 12

The clone on both sides, 120 s games, one per server, whole wave timed including launch, run twice in both orders on
an idle host (`scripts/probe_sides.py`):

| servers | wall for the wave | game-seconds per wall-second | Lua timeouts | decisions per game |
|---|---|---|---|---|
| 12 | 148 s, 139 s | 9.7, 10.4 | 43, 40 | 1524, 1540 |
| 8 | 79 s, 75 s | 12.2, 12.8 | 14, 14 | 2175, 2118 |

Eight servers give about 25% more game time per hour than twelve, a third of the lockstep timeouts, and 40% more
decisions per game (with twelve, the Lua side gives up waiting and the game runs on without a decision). The Lua
lockstep busy-spins while it waits for Python, so each extra server costs a thread of spin and slows the very
process it waits for. Training runs use 8 servers from here.

## 2026-10-28 bc_v3 (canonical frame): the gate passes

Same recipe as bc_v2 on the v3 cache (Dire rotated 180 degrees): type accuracy 73% vs a 60% majority rate, 2,269
updates, 18 min. 12 games vs passive, 300 s, six per side (`runs/eval_bc_v3_passive`): Radiant 1, 8, 0, 4, 9, 3 last
hits (median 3.5), Dire 4, 5, 8, 2, 2, 5 (median 4.5), levels 3 to 4 on both sides. The overall median is the
clone's old 4, but for the first time Dire farms at all (bc_v2 and every RL checkpoint: 0, level 1). Gate passed;
stage 1 starts from this checkpoint.

## 2026-10-28 overlap A/B: no gain at 8 servers

Four iterations each, 8 servers, vs passive, from bc_v3, GPU learner. Plain: 388 s for four iterations (97 s each;
decisions 6 ms, servers 7 to 9x, update 9.5 s). `--overlap`: 403 s, and one learner process exited 1 so an iteration
was lost. With 8 servers the update is 10% of an iteration, which caps the overlap's gain at 10%, and it adds a
one-update policy lag. Not used; the flag stays for a larger fleet.

## 2026-10-28 st1_v1: curriculum stage 1 (vs passive Valve, 8 servers, from bc_v3)

`--instances 8 --p-valve 1 --p-pool 0 --difficulty 0 --cap 300 --iterations 60 --eval-every 10 --eval-games 12`,
GPU learner, surrender timer 3600. Every wave is the live policy against Valve's passive bot (which still takes
creeps: 15 to 23 last hits per game), alternating sides per env. Vs passive is now in-distribution; vs unfair is the
held-out evaluation. Pre-registered: per-side training last hits above the clone's 4 by iteration 20 and rising
through 60; if it plateaus near the clone, the anchor KL (kl_coef 0.02) is the first suspect, then the last-hit
timing features (creep hp velocity, attack readiness, projectile-adjusted killable flag).

st1_v1 progress: iteration 10 evaluation vs passive median 8.5 last hits (Radiant 13, 3, 11, 7, 8, 10; Dire 2, 14,
6, 10, 9, 4), level 4 to 5, vs unfair 5.5: the best evaluation of the project. Iteration 20: vs passive 4.0 (three
Radiant games at level 1), vs unfair 3.5. Training last hits over 20 waves: Radiant waves average 6.0, Dire 4.8, no
visible slope. Iteration 22 lost to an operator error: the timing features (UNIT_DIM 16 to 19) were edited in the
working tree while the run was live, and the GPU learner is a fresh process each update, so it imported the new
dims and could not load the 16-dim weights ("learner exited 1"). Reverted via git stash; the rule is now: no edits
to model or feature code while a run is live.

## 2026-10-28 st1_v1 result and the real death penalty

Evaluations vs passive at iterations 10, 20, 30, 40: medians 8.5, 4.0, 7.0, 3.5 with a growing share of games at
0 last hits and level 1; training last hits fell to 2 to 3 from iteration 44 and 0.0 at 49; the iteration-50
evaluation vs unfair was 0 in 11 of 12 games. The same collapse as every self-play run, now against a fixed
passive opponent with the Dire frame fixed, so neither the opponent nor the frame was the cause.
The cause is in the collector. A 1v1 game ends early by the mode's own rules (kills, the tier-1 tower), without a
fort line; 1 to 6 of the 8 games per wave ended that way (`ends: post_game_log`). For those games `w` fell back to
`reward.winner()`, which scores by deaths, so the side that died once got the -1 terminal and its opponent +1. A
game where the agent farms 7 last hits and dies once nets about -0.2; a game spent in the fountain nets 0. The
log's W-D-L counters show it directly: `valve: [0, 5, 3]` against a bot that never attacks. The "no death penalty"
correction above was itself wrong: the explicit penalty was removed, but this fallback re-created it for every
rule-ended game, and sp_v7 through st1_v1 all trained against it. Fix: the terminal reward comes from the fort line
only; the fallback still labels the log's W-D-L. st1_v2 re-launches stage 1 from bc_v3 with nothing else changed;
the kl_coef and timing-feature ladder applies only if st1_v2 also decays.

## 2026-10-29 st1_v2: the first run that did not collapse

Same command as st1_v1 (stage 1 vs passive, 8 servers, from bc_v3, 60 iterations, GPU learner), the only change
the collector fix from 0b4ad12: the terminal reward comes from the fort line only. Started 22:11 on 2026-10-28,
2.1 h (`wall_s` 7590 in the final summary; the per-iteration log's `wall_s` excludes game time, do not sum it).

Training last hits per wave: 3.75 at iteration 1, 7.0 by 5, 10.5 at 25, then 7.4 to 10.75 with no visible slope
through 60 (8-game samples swing that much on noise alone; Radiant waves about 9.0, Dire about 7.9). Entropy stayed
at 0.47 to 0.59 and kl_anchor climbed to 0.13 to 0.16 inside each 20-iteration anchor block, so the policy kept
moving. Games ending by the mode's rules fell from 6 of 8 at iteration 1 to 0 of 8 from iteration 58: the agent
stopped dying once dying only cost farm and hp shaping, which is the removed death penalty working as intended.

Evaluations (12 games, median last hits / level, draw rate):

| iteration | vs passive | vs unfair |
|---|---|---|
| 10 | 8.0 / 4, 0.58 | 7.0 / 3.5, 0.50 |
| 20 | 6.5 / 4, 0.50 | 10.0 / 4.5, 0.92 |
| 30 | 9.5 / 5, 0.92 | 9.0 / 4, 0.83 |
| 40 | 9.0 / 5, 1.00 | 9.0 / 4.5, 0.83 |
| 50 | 9.0 / 5, 1.00 | 11.0 / 5, 1.00 |
| 60 | 9.0 / 5, 1.00 | 9.5 / 5, 1.00 |

The hider mode is gone: the per-game minimum vs passive rose from 2 at iteration 10 to 6 at 60 (games: 6, 7, 7, 8,
8, 9, 9, 9, 11, 12, 13, 20). Per side at 60: vs passive Radiant 8.5, Dire 9; vs unfair Radiant 15 (7, 15, 17, 18,
15, 10), Dire 7.5. Denies are 0.0 in every evaluation: `units[15]` (killable) is enemy-only, so the model has no
low-hp signal on its own creeps; the parked timing features (dps on every unit, projectiles in flight) cover both.
Twice the clone (9 vs 4), half of Valve unfair (20 to 26), a quarter of a human (30 to 38). The stage-1 gate of 20
per side is not met.

The pre-registered ladder (kl_coef, then timing features) was conditioned on decay toward the clone, which did not
happen, and the kl_anchor numbers say the anchor is not pinning the policy, so kl_coef is a weakly motivated rung
now. Next: continue st1_v2 unchanged for 120 more iterations (`--init runs/st1_v2/policy.pt` restores the weights
only: Adam state and the anchor start fresh at those weights). Stopping rule, written before launch: if the
iteration-120 evaluation vs passive is still in the 9 band, the flat stretch is real and the timing features go in
(bc_v4 with cache v4, gated per side against bc_v3's 4.5 / 3.5, then st1_v3 against st1_v2).

## 2026-10-30 overnight: st1_v2b (control), st1_v3 (optimizer), bc_v4 + st1_v4 (timing features)

`scripts/overnight_1029.sh`, one fleet at a time, each stage 60 iterations from the same settings as st1_v2 unless
stated, about 2.1 h per stage. WSL was shut down around 09:30 (Windows did not reboot; its uptime dates from 10-27), which killed st1_v4 at
iteration 51; it was already at 0.

st1_v2b: st1_v2's weights continued unchanged. Evaluations vs passive 10.5, 11.5, 10.0, 0.0, 9.5, 11.0; vs unfair
11.5, 10.0, 9.5, 0.0, 10.5, 11.5. Final per side vs passive Radiant 9 to 18 (median 12), Dire 5 to 14 (median 10);
the Valve bot in the same games: 20. So 60 more iterations moved 9 to 11, and the run went through a dip and
recovered: iterations 35 to 47 at 0 to 3 last hits, with entropy rising 0.53 to 0.99 from iteration 34 while the
per-update approx_kl stayed at 0.005 to 0.007 (no single large step; the policy got more random over five updates,
farmed less, and came back by iteration 50 to 10.5). The anchor refresh at 40 landed on the collapsed policy and the
run recovered anyway, so with the death penalty gone the hider is no longer an attractor, but the dip shows the
optimisation is not stable either.

st1_v3: same weights, lr 3e-4 and 4 epochs. approx_kl 0.0145 and clipfrac 0.14 per update (st1_v2: 0.0036 /
0.04), no dip. Evaluations vs passive 10.5, 10.5, 11.0, 10.0, 11.0, 10.0; vs unfair 9.0, 9.5, 8.0, 8.0, 11.0, 13.0.
Same band as the control, more deaths (8 to 10 per 12 games vs 3), level 4 instead of 5. Six times the optimisation
per wave did not raise the ceiling: the plateau at 10 to 11 is not an under-training problem. The default optimizer
stays.

bc_v4: the clone retrained on cache v4 (timing features: incoming dps per unit, attack projectiles in flight, who
targets me, own attack readiness). Type accuracy 78% (bc_v3: 73%, majority 63%), 18 min. Gate vs passive, 12
games: Radiant 5, 6, 7, 9, 10, 10 (median 8.0, bc_v3 3.5), Dire 3, 4, 4, 6, 6, 8 (median 5.0, bc_v3 4.5). The best
clone so far, on both sides.

st1_v4: stage 1 from bc_v4, st1_v2's settings. Iterations 1 and 2 at 5.4 and 5.3 last hits (return +0.4, +0.57),
iteration 3 at 1.5, iteration 4 at 0.0 and never back: entropy fell 0.52 to 0.35, kl_anchor only 0.05 to 0.12,
every evaluation 0 / level 1. Not the st1_v2b pattern (entropy up) and not a large step: a confident drift into
not laning in the first three updates. The value head is untrained at iteration 1 (BC trains no value; loss_v 0.057
at iteration 1, 0.007 by 4), so the first updates' advantages are noise around a random baseline; st1_v2 started
the same way and happened to survive. The features are not exonerated or convicted by this run: st1_v4 collapsed
before the features could matter. The v4 code is in the working tree, uncommitted; bc_v4 and all v3-dim
checkpoints (st1_v2, st1_v2b, st1_v3) are mutually incompatible with each other's featurizer.

Where it stands: best policy st1_v2b at 11 last hits vs the passive bot's 20 (55%), level 5, 3 deaths in 12 games,
0 denies. Next: a value warm-up (policy frozen for the first K iterations so the critic fits before the actor
moves), then stage 1 from bc_v4 again (st1_v5). If st1_v5 farms past st1_v2's 9 at iteration 30, the warm-up is
kept and the features are in; if it collapses again, the collapse is in the features and v4 is reverted.

## 2026-11-03 st1_v5 and st1_v5w: RL from the timing-feature clone collapses every time, and not because of the critic

`scripts/overnight_1103.sh`, with a watchdog (iteration 8 or later and the last four waves under 1 last hit).
st1_v5, stage 1 from bc_v4 with st1_v2's settings: waves 4.4, 3.5, 0.1, 0.0 ... stopped at iteration 8. The same
shape as st1_v4 (5.4, 5.3, 1.5, 0.0): the policy leaves the lane on its second or third update.
st1_v5w, the same with `--value-warmup 5` (updates 1 to 5 train the value head only; trunk and policy heads get
grad=None, so Adam does not touch them): waves 8.4, 4.2, 5.2, 5.6, 4.6 with the policy frozen at bc_v4 (loss_v
0.087 to 0.005 over those five), then 4.5, 4.1, 1.4, 0.5, 0.1, 0.0 once the policy trained. A fitted critic
changed nothing: the collapse takes the same four updates. The iteration-10 evaluation was 0 / level 1 in all 24
games.
st1_v4's iteration-5 checkpoint, 12 games vs passive each way: sampled 0 in 12, greedy (argmax) 0 in 12. Hiding is
the policy's mode, not a sampling artefact. The evaluations record no worldstates, so there is no position trace;
level 1 in every game means the hero never stood within experience range of a dying creep.

Score so far: RL from the v4 features collapses 3 of 3 (st1_v4, st1_v5, st1_v5w) in the first four policy updates;
RL from the v3 features survived 1 of 1 under the fixed collector (st1_v2; st1_v2b dipped at 35 and recovered).
What v4 adds is almost entirely "damage coming at me": per-unit incoming dps, attack projectiles in flight, who
targets me. Those make the hp-difference shaping (W_HP 0.1, relative hp, dense) directly predictable from the
observation, where the last-hit term (0.15 per last hit, sparse) is not; the first updates then buy the cheap
reward, retreat from anything that attacks, and the hero stops reaching the lane. A policy without those inputs
cannot learn that avoidance in four updates. Test: `DOTASIM_W_HP=0` (the weight now reads that env var; it lands in
the run's config.json) from bc_v4, same command, watchdog on. Farms past iteration 10 and the shaping is the
culprit and stays at 0 or a tenth; collapses again and the features themselves go, back to v3.

## 2026-11-03 st1_v6: the hp shaping is not the cause either

Stage 1 from bc_v4 with `DOTASIM_W_HP=0` (config.json records W_HP 0.0), watchdog on: waves 6.0, 4.25, 1.88,
0.38, 0.12, 0.0, 0.0, 0.0, stopped at iteration 8. The same four-update collapse as st1_v4, st1_v5 and st1_v5w,
with no reward term left that favours retreating: with the hp difference off, the shaping is last hits, denies,
level and net worth, all of which only a hero in lane can earn. The policy still walked out of lane in three
updates and got more deterministic doing it (entropy 0.51 to 0.34). So: not the critic (st1_v5w), not the hp
shaping (st1_v6), not sampling (greedy 0 in 12). Four of four from the v4 clone.

The comparison that is missing is the v3 side: under the fixed collector only one run ever started from a v3 clone
(st1_v2, survived), and st1_v2b's dip at iteration 35 shows the same dynamics can go wrong on v3 too. One survivor
of one is consistent with an 80% collapse rate. Control: st1_v2c, stage 1 from bc_v3 with the v3 code (worktree
`../dotasim-v3` at dd5e662), st1_v2's exact command, watchdog on (`scripts/run_st1_v2c.sh`). Collapses: the problem
is PPO from a clone in general and the fix is in the first updates (a stronger anchor or lower lr early), not in the
features. Survives: v4 collapses specifically, and the features go back to v3 while the writeup records why.

## 2026-11-03 st1_v2c: the v3 control drifts too, and two identical runs disagree by a factor of two

Stage 1 from bc_v3 with the v3 code (worktree at dd5e662), st1_v2's exact command and config (the config.json diff
is the start time and the paths; the commits between the two runs are docs and the driver). Waves 1 to 12: 3.25,
4.25, 3.75, 3.88, 3.75, 3.75, 2.5, 1.75, 2.88, 4.88, 4.75, 3.62. st1_v2 was at 9.25 by wave 3 and 7 to 9 through
wave 12; st1_v2c never passed 4.88. Then the slide: 2.62, 1.5, 1.12, 1.12, 2.5, 1.38, 1.38, 1.25, 0.0 (iteration
21, return -0.34, the hider's number). Evals, 12 games each: iteration 10 vs passive 5 of 12 games at level 1 with
0 last hits, the other 7 farming 4 to 10; vs unfair 3 of 12 at level 1; iteration 20 vs passive 8 of 12 at level 1,
last hits [0 x9, 1, 5, 5]. The clone itself (bc_v3 gate) hides in 2 of 12; st1_v2 at iteration 10 in 0 of 12.
So the per-game hiding mode is in the clone already, and PPO grew it from 2 of 12 to 8 of 12 in 20 updates. The
watchdog (four waves under 1.0) only catches the v4-style collapse; this one took 20 iterations to reach it.
(Caveat: tests/test_record_game.py was run by mistake during iterations 13 to 20 and shared the CPU with the fleet
for ten minutes; the slide had started at iteration 13 before it and continued after it.)

Reading: PPO from a clone drifts out of lane on v3 as well, 1 of 2 runs by iteration 15, where v4 does it 4 of 4 by
iteration 4. The variance between two identical v3 runs (9 vs 4 last hits at the same iteration) is the headline:
every single-run conclusion so far (st1_v2 "first non-collapsing run", st1_v3 "optimizer ruled out", bc_v4's
gate gain) sits inside that spread. v4 is not exonerated, it is just faster.

Anchor KL says a stronger anchor will not hold it: st1_v4/v5/v6 collapsed at kl_anchor 0.045 to 0.05 (iteration
3), the same distance st1_v2c had at iteration 3 to 4 while still farming. Hiding is KL-close to the clone.

Two side findings while it ran. (1) Feature v4 unit column 18 ("this unit attacks me") is identically zero in all
8.6 M unit rows of the v4 cache: attack targets resolve to the enemy hero's handle (62 to 332 attacks per recorded
game) but never to the own hero's, because in a team's own worldstate stream its hero carries the player slot (1 for
Radiant, 6 for Dire) as its handle. The recordings came from the same dedicated-server stream, so the column is dead
live too, and column 16 (incoming dps) never attributes damage to the own hero either. Not tonight's mechanism
(a constant input gets no gradient), a cache rebuild and BC retrain later. (2) The integer level term is a poor
in-lane signal for PPO: with lambda 0.95 the credit horizon is about 20 decisions (3 s), the level jumps once per
45 s, so standing in lane is credited only for the 3 s before a level-up while every creep hit on the hero is
charged immediately. XP ticks at every nearby creep death and the stream carries `xp_needed_to_level`.

Change (commit after this entry): the level term is now the fractional level, `level + 1 - xp_needed/XP_NEED[level]`
(`reward.xp_level`; XP table 240/400/520/600/680/760/800 per level, 1 to 4 and 7 confirmed on the recordings), cached
per hero in the env and the loader like `hp_frac`, monotone (the stream reports 0 on the level-up frame and the
cumulative total on dead heroes). Potential-based, so episode returns are unchanged; the trace golden was regenerated
(the XP term is 0.01 to 0.02 per creep death, the 0.1 level jumps are gone). `DOTASIM_XP_LEVEL=0` restores the
integer level; config.json "reward.level" records which. Next, chained on st1_v2c's DONE (`scripts/run_after_v2c.sh`):
st1_v7 = bc_v4 with the fractional level, watchdog on (a verdict in four updates); survives: st1_v7b 60 more;
collapses: st1_v7lr (bc_v4, integer level, lr 3e-5) as the cheap slowing control, then st1_v2d (st1_v2b continued 60
iterations under the v3 code, stock reward) so the night ends with a last-hit number either way. "Survived" for st1_v7
means the level-1 fraction in its iteration-20 eval is not above bc_v4's 0 of 12, not merely passing the watchdog.
Known broken before tonight: tests/test_ppo_integration.py::test_full_size_update_budget feeds v3-dim (16) windows
into the v4 net (19); untouched.

## 2026-11-03 st1_v7: the fractional level changes nothing

Stage 1 from bc_v4 with the fractional level (config.json "reward.level": fractional), watchdog on: waves 6.12, 4.12,
2.88, 0.38, return +0.52 to -0.27, entropy 0.52 to 0.41, anchor KL 0.015 to 0.098. The same four-update schedule
as st1_v4, st1_v5, st1_v5w and st1_v6. Stopped by hand at iteration 4 (the chain script was killed from a
`wsl.exe -- bash -c` call and the tab's session teardown took the trainer with it; nothing lost, the verdict was in).
Five of five from bc_v4, each with a different single knob (critic warm-up, hp shaping off, sampling, fractional
level), all the same shape. The reward side is not where the signal is. A denser in-lane term was the last cheap
reward idea; the next step is a recording of what the collapsed policy actually does (`scripts/record_policy.py`,
`scripts/hider_path.py`): never leaves the fountain (pre-game steps have no reward at any lambda: keep the clone's
behaviour on reward-free steps, entropy up or a BC auxiliary loss), walks out then retreats before creeps meet
(credit horizon: lambda 0.995 or several waves per update), or wanders elsewhere (a feature or frame bug on the v4
path).

## 2026-11-03 what the hider does: a walk into the map edge, already in the clone

Three recorded games of st1_v4's iteration-5 checkpoint (the collapsed policy; `scripts/record_policy.py`, path
with `scripts/hider_path.py`), Radiant vs passive. All three identical to the unit: leaves the fountain at -83 s,
is 1500 units from the lane centre at -58 s (it does walk to lane), turns south, is at (190, -7600) at -28 s and from
+2 s stands at (864, -8544), the southern map boundary, 8256 from the centre, for the remaining 300 s. Level 1, 0
last hits. bc_v4 itself, same harness: wanders the Radiant jungle pre-game, gets within 450 / 62 / 11 units of the
centre, and in two of three games ends parked at (-1696, -8608), the same boundary, from 244 s and 153 s. So the
hider is an absorbing state of the clone's own dynamics: in a state with no units nearby the net says "move
south", the hero walks until the map edge stops it, the observation then never changes and neither does the
action. Humans never stand at a map edge, so the state is out of distribution for the clone and its output there is
arbitrary but deterministic. RL from bc_v4 amplifies the entry to that state; v3 clones have a weaker version
(bc_v3 2 of 12 games at level 1).

Why PPO cannot fix it on its own: the decisive turn happens at about -30 s, before creeps spawn, and the cost
(a hider's -0.34 against a farmer's +0.5) only materialises from +30 s. GAE with lambda 0.95 and gamma 0.9995
credits about 20 decisions (4 s): the turn gets no signal at any reward weight, which is why five reward-side
knobs changed nothing. Pre-game demo labels are 91% move (the human walks to lane), so this is not a
sharpening-to-idle story. Next: st1_v8 = bc_v4, `--lam 0.995` (horizon about 3 minutes; every pre-game step of a
hiding game then carries the -0.34 vs +0.5 contrast), fractional level, nothing else changed, watchdog on
(`scripts/run_st1_v8.sh`, stop between stages with runs/STOP_CHAIN). If that holds, st1_v8b continues 60 more. If
it does not, the next rung is a potential on the distance to the lane centre (immediate credit for walking away
from it) and, longer term, a clone that has seen the map edge.

## 2026-11-03 st1_v8: lambda 0.995 holds where five v4 runs collapsed

Stage 1 from bc_v4, `--lam 0.995`, fractional level, otherwise st1_v2's command (config.json ppo.lam 0.995, git
40efaa5). Waves 1 to 9: 4.5, 3.75, 5.38, 3.88, 3.5, 4.12, 6.88, 7.38, 5.12; return 0.24 to 0.72, never negative;
entropy 0.48 to 0.54 (the collapses fell to 0.34 to 0.41); anchor KL 0.017 to 0.094, the same distance the
collapsed runs covered. Iteration-10 eval vs unfair (it runs before the passive one): last hits [1, 1, 2, 2, 2, 4, 5, 5, 6, 7, 7, 9],
levels 4 to 5, no game at level 1 (st1_v2c at the same point 3 of 12 vs unfair), 4 deaths in 12, the unfair bot
at 11 to 25. Vs passive: [3, 3, 4, 5, 5, 6, 6, 6, 6, 6, 12, 13], levels 4 to 5, 2 deaths in 12, the
passive bot at 15 to 24 (bc_v4 gate: 3 to 10). First run from the v4 clone past
the four-update schedule, and the only knob that touched the mechanism the recording showed: the pre-game turn
toward the map edge now carries the whole-game contrast instead of nothing. One run; the band so far is the
clone's own (4 to 7), so the question for the rest of the night is whether it climbs the way st1_v2 did (9 by
iteration 10, 11 after 120). The chain continues as st1_v8b if it reaches 60 iterations.
Iteration 20: waves 11 to 20 were 6.88, 4.75, 4.75, 5.25, 7.0, 6.25, 5.5, 6.88, 6.62, 7.12 (the last nine all at
4.75 or more), return up to 0.88, entropy 0.52 to 0.54, anchor KL 0.11. Eval vs passive [3, 4, 5, 6, 6, 6, 8, 9,
12, 14, 16, 21], median 7, 1 death in 12; vs unfair [3, 5, 5, 6, 7, 9, 10, 10, 10, 10, 11, 16], median 9.5; no game
at level 1 in either. st1_v2 at its iteration 20 was at a median of about 8 vs passive; st1_v2b's best was 11 after
120 iterations. One game at 21 last hits is the first time a trained policy has reached the Valve passive bot's own
range (15 to 24) in a game.
Iteration 30: waves 21 to 30 were 10.12, 8.62, 9.0, 9.75, 6.38, 8.12, 9.75, 8.25, 9.5, 9.75 (mean 8.9), return up
to 1.18, entropy 0.51 to 0.54. Eval vs passive [5, 6, 7, 8, 8, 9, 9, 9, 10, 12, 14, 15], median 9, 4 deaths in 12,
the passive bot at 17 to 23; vs unfair [8, 9, 10, 10, 10, 11, 12, 12, 13, 13, 14, 15], median 12, 0 deaths, no game
below 8. st1_v2b's best after 120 iterations was 11 vs passive and 11.5 vs unfair; st1_v8 is past that at 30. No
game at level 1 in any eval so far.
Iteration 40: waves 31 to 40 were 10.0, 11.25, 9.62, 9.5, 9.75, 8.88, 11.62, 8.12, 9.0, 9.12 (mean 9.7). Eval vs
passive [6, 7, 8, 10, 10, 10, 10, 10, 12, 14, 14, 15], median 10, 0 deaths; vs unfair [5, 6, 6, 6, 9, 9, 9, 10,
10, 13, 19, 22], median 9.5, 2 deaths. Still no game at level 1.
Iteration 50: waves 41 to 50 were 10.5, 9.88, 10.5, 7.25, 11.5, 10.25, 11.5, 12.0, 9.12, 10.25 (mean 10.3). Eval vs
passive [4, 5, 6, 8, 9, 9, 9, 10, 11, 11, 12, 15], median 9, 3 deaths; vs unfair [5, 8, 8, 9, 9, 10, 10, 11, 13,
13, 14, 14], median 10, 0 deaths. Evals have sat at a median of 9 to 10 since iteration 30 while the waves kept
climbing to about 10; no game at level 1.
Iteration 60 (end, 2 h 14 min): waves 51 to 60 were 13.25, 11.0, 12.0, 8.75, 12.5, 10.0, 10.25, 9.0, 13.12, 8.88
(mean 10.9). Eval vs passive [5, 6, 7, 9, 9, 9, 11, 12, 12, 13, 13, 14], median 10, 0 deaths; vs unfair [6, 7, 9,
9, 10, 10, 11, 11, 13, 13, 14, 17], median 10.5, 1 death. Summary of st1_v8: first run from the v4 clone to
survive, and the best policy so far at 60 iterations (st1_v2b needed 120 for 11). Per-decile wave means 4.5, 5.3,
8.9, 9.7, 10.3, 10.9: still rising at the end, slower after 30. Entropy 0.54 at 20, 0.46 at 60. Continued as
st1_v8b (`--lam 0.995`, init runs/st1_v8/policy.pt, 60 more iterations, 22:50).

## 2026-11-03/04 st1_v8b: st1_v8 continued (lambda 0.995, 60 more iterations)

Iteration 10: waves 11.12, 8.75, 12.5, 9.5, 11.12, 11.25, 12.88, 8.0, 13.75, ... (mean 11.0 over the first nine);
entropy 0.42 to 0.46. Eval vs passive [2, 4, 7, 9, 9, 10, 10, 11, 11, 11, 12, 17], median 10, 1 death; vs unfair
[6, 7, 7, 8, 10, 10, 11, 12, 12, 13, 15, 17], median 11.5, 0 deaths. No game at level 1.
Iteration 20: waves 11 to 20 were 12.12, 12.0, 13.5, 9.75, 12.38, 11.12, 11.25, 10.5, 10.38, 11.5 (mean 11.5).
Eval vs passive [5, 9, 9, 11, 11, 11, 13, 14, 16, 17, 19, 22], median 12, 0 deaths; vs unfair [6, 7, 10, 10, 11,
11, 12, 13, 15, 17, 17, 17], median 12, 0 deaths. Best eval so far (cumulative iteration 80 from bc_v4).
Iteration 30: waves 21 to 30 were 14.88, 9.88, 12.5, 9.12, 12.12, 8.75, 13.12, 10.62, 10.0, 10.12 (mean 11.1).
Eval vs passive [7, 8, 11, 12, 13, 14, 14, 14, 14, 16, 18, 20], median 14, 1 death; vs unfair [7, 10, 11, 12, 12,
13, 13, 14, 14, 15, 16, 17], median 13, 0 deaths. Median 14 vs passive is 70% of the passive bot's own 20.
Iteration 40: waves 31 to 40 were 11.12, 11.5, 12.0, 12.12, 17.0, 11.0, 12.75, 14.0, 12.12, 12.38 (mean 12.6; the
17.0 is the first wave inside the passive bot's own range). Eval vs passive [9, 9, 9, 10, 10, 12, 13, 14, 15, 15,
16, 17], median 12.5, 1 death, no game under 9; vs unfair [9, 10, 10, 11, 12, 13, 14, 14, 15, 15, 15, 18], median
13.5, 0 deaths. Entropy 0.38 to 0.41 through this decile.
Iteration 50: waves 41 to 50 were 14.38, 11.38, 13.88, 12.0, 15.38, 9.75, 14.0, 12.5, 14.12, 10.25 (mean 12.8).
Eval vs passive [5, 6, 8, 11, 12, 14, 16, 17, 17, 21, 23, 26], median 15, 0 deaths, the top three games above the
passive bot's usual 20 to 24; vs unfair [3, 7, 10, 10, 11, 12, 15, 16, 16, 17, 19, 21], median 13.5, 1 death.
The spread widened (5 to 26): some games are now at human-range last hits and some still at the clone's.
Iteration 60 (end, 2 h 7 min, 00:57): waves 51 to 60 were 13.88, 11.62, 14.75, 10.25, 13.62, 10.0, 14.12, 12.62,
13.5, 11.5 (mean 12.6). Eval vs passive [10, 10, 11, 14, 15, 15, 15, 16, 16, 16, 16, 19], median 15, 0 deaths, no
game under 10, the passive bot at 12 to 29 in the same games; vs unfair [8, 8, 10, 10, 10, 11, 12, 14, 14, 14, 15,
15], median 11.5, 2 deaths. Entropy 0.35 at the end (0.54 at st1_v8's iteration 20).

Night summary, 2026-11-03/04. Starting point: 11 last hits (st1_v2b) and every run from the better v4 clone
collapsing in four updates. Ending point: median 15 vs passive and 11.5 to 13.5 vs unfair after 120 iterations
from bc_v4 (runs/st1_v8b/policy.pt), with no hider game in 12 evals of 24 games. The chain of findings: the v3
control (st1_v2c) drifted too, so the collapse was general; the recorded games showed the hider is a walk into
the southern map edge decided 30 to 60 s before any reward; lambda 0.95 cannot credit that, lambda 0.995 can,
and lambda 0.995 held where five reward-side knobs had not. Precisely: st1_v8 differs from st1_v7 by lambda
alone, so lambda is necessary; whether it suffices without the fractional level is untested (ablation for later:
bc_v4, `--lam 0.995`, `DOTASIM_XP_LEVEL=0`). And st1_v8 is one run; the variance entry above says what one run is
worth, so the next slot is an exact replicate (st1_v8r, watchdog on) before more continuation. Caveat on the
recording: the collapsed policy parked at the edge in 3 of 3 games (clean); bc_v4 did so in 2 of 3 in that
harness while its 12-game gate eval had 0 games at level 1, so either three games is too few or the recording
path perturbs timing; the writeup should say the former without overstating the latter. Still open: the gate (20 per side) is not met,
the passive bot takes 20 to 24 in the same games, denies are 0 throughout, entropy is falling slowly, and the
v4 feature column 18 is dead. Next: continue (st1_v8c) while it climbs; then stage 2 (vs easy..unfair).

## 2026-11-04 st1_v8r: the replicate holds too

Exact replicate of st1_v8 (bc_v4, `--lam 0.995`, fractional level, git 8edb50e), watchdog on. Waves 1 to 8: 5.38,
4.25, 4.25, 5.88, 3.5, 3.88, 5.75, 4.88, return 0.21 to 0.67, entropy 0.46 to 0.51. st1_v8's first eight were 4.5,
3.75, 5.38, 3.88, 3.5, 4.12, 6.88, 7.38. Score from bc_v4: 2 of 2 survive the four-update schedule at lambda 0.995,
0 of 5 at lambda 0.95. Continues to 60, then st1_v8c (st1_v8b continued).
st1_v8r stopped by hand at 01:15 (iteration 10, waves 9 to 10 pending in the log) because the user wanted the
machine; not a collapse. The chain's st1_v8c stage did not start. Resume: `scripts/run_st1_v8r.sh` minus the
replicate line, or directly st1_v8c from runs/st1_v8b/policy.pt with `--lam 0.995`.

## 2026-11-04 st1_v8c: st1_v8b continued (lambda 0.995, 60 more; chain `scripts/run_st1_v8c.sh`)

Started 03:29 after the user's break. Iteration 10: waves 14.75, 12.62, 18.25, 12.25, 14.0, 11.75, 12.5, 12.12,
16.75, 12.12 (mean 13.7; 18.25 is the highest wave so far), entropy flat at 0.36 to 0.38. Eval vs passive [5, 11,
12, 13, 13, 14, 16, 17, 17, 19, 19, 19], median 15, 1 death; vs unfair [4, 4, 7, 8, 8, 9, 10, 12, 12, 12, 15, 16],
median 9.5, 1 death. No game at level 1. The results page (Dashboard artifact) was built from the runs so far.
Iteration 20: waves 11 to 20 were 12.25, 11.88, 11.75, 12.75, 15.88, 12.88, 14.25, 12.25, 12.62, 12.0 (mean 12.9),
entropy 0.35 to 0.39. Eval vs passive [5, 6, 8, 9, 10, 10, 10, 13, 14, 14, 16, 16], median 10, 0 deaths; vs unfair
[7, 7, 8, 10, 10, 10, 11, 12, 12, 14, 15, 20], median 10.5, 0 deaths. Twelve-game eval medians have swung between
10 and 15 across the last five evals while the waves sit at 12 to 14: the eval is noisier than the trend.
Iteration 30: waves 21 to 30 were 12.25, 13.25, 14.0, 12.38, 15.88, 12.88, 16.12, 14.0, 17.38, 14.0 (mean 14.2, the
highest decile so far), entropy 0.38 to 0.40 (up from 0.36). Eval vs passive [7, 11, 11, 14, 14, 14, 14, 16, 16,
16, 17, 24], median 14, 3 deaths; vs unfair [9, 9, 10, 11, 11, 12, 13, 13, 14, 14, 18, 21], median 12.5, 0 deaths.
Iteration 40: waves 31 to 40 were 16.38, 12.62, 14.12, 11.5, 17.38, 12.12, 16.38, 13.0, 15.75, 12.38 (mean 14.2),
entropy 0.39 to 0.41. Eval vs passive [10, 10, 10, 11, 12, 14, 16, 16, 16, 18, 20, 25], median 15, no game under
10, 2 deaths; vs unfair [9, 12, 12, 14, 14, 14, 16, 16, 17, 19, 22, 23], median 15, 0 deaths, the best unfair eval
so far (cumulative iteration 160 from bc_v4).
Iteration 50: waves 41 to 50 were 16.75, 13.25, 15.5, 15.88, 17.5, 12.88, 17.0, 18.25, 17.12, 14.38 (mean 15.9),
entropy 0.39 to 0.41. Eval vs passive [13, 14, 14, 15, 15, 16, 19, 19, 19, 20, 22, 25], median 17.5, no game
under 13, 1 death; vs unfair [10, 11, 11, 13, 15, 15, 16, 16, 17, 19, 20, 26], median 16, 2 deaths. Best eval of
the project on both bots; the stage gate (20 per side) is within reach of the top half of the games.
Iteration 60 (end, 2 h 46 min, 06:15): waves 51 to 60 were 15.88, 14.88, 17.25, 14.75, 15.5, 16.5, 15.88, 13.75,
15.5, 13.75 (mean 15.4), entropy 0.40 to 0.42. Eval vs passive [11, 12, 13, 14, 15, 15, 16, 17, 18, 20, 21, 26],
median 15.5, 4 deaths, the passive bot at 7 to 29 in the same games; vs unfair [9, 10, 13, 14, 14, 14, 15, 15, 16,
16, 17, 18], median 14.5, 3 deaths. Decile wave means over st1_v8c: 13.7, 12.9, 14.2, 14.2, 15.9, 15.4. The entropy
tripwire (under 0.30) did not fire, so st1_v8d continues with the default entropy bonus (06:15, 60 more).

## 2026-11-04 st1_v8d: st1_v8c continued (lambda 0.995, default entropy bonus, 60 more)

Iteration 10: waves 18.12, 13.25, 17.75, 15.12, 16.25, 13.12, 16.5, 14.5, 15.75, 13.75 (mean 15.4), entropy 0.38
to 0.41. Eval vs passive [5, 6, 8, 10, 10, 12, 12, 13, 13, 17, 19, 21], median 12, 3 deaths; vs unfair [6, 9, 10,
11, 12, 13, 13, 15, 15, 15, 18, 19], median 13, 4 deaths. A weaker eval than st1_v8c's last two while the waves
stay at 15: eval noise again, with more deaths than usual.
Iterations 20 and 30: waves 11 to 30 averaged 14.8 (12.88 to 17.62), entropy 0.39 to 0.44 (rising slightly).
Eval at 20 vs passive [3, 7, 8, 8, 11, 12, 16, 16, 16, 18, 19, 21], median 14, 6 deaths; vs unfair [8, 13, 15,
16, 16, 17, 17, 17, 20, 20, 21, 22], median 17, 2 deaths (best unfair eval). At 30 vs passive [7, 11, 11, 14, 14,
14, 15, 16, 18, 18, 21, 22], median 14.5, 2 deaths; vs unfair [10, 13, 13, 13, 14, 14, 16, 16, 16, 17, 17, 17],
median 15, 2 deaths. The waves have sat at 14 to 16 since st1_v8c's iteration 40: a plateau around 15, with evals
ranging 12 to 17.5 from the same policy band.
Iteration 60 (end, 2 h 47 min, 09:02): decile wave means 15.4, 14.9, 14.8, 14.8, 16.1, 15.5; entropy rose through
the run to 0.43 to 0.46. Evals: at 40 vs passive median 16 (10 to 23, 2 deaths), vs unfair 14.5 (1 death); at 50
vs passive median 16.5 (7 to 23, 0 deaths), vs unfair 16.5 (3 deaths); at 60 vs passive [10, 14, 15, 16, 16, 17,
17, 18, 19, 19, 20, 26], median 17, 1 death, the passive bot at 9 to 26 in the same games; vs unfair [11, 11, 12,
13, 15, 15, 18, 19, 21, 21, 22, 23], median 16.5, 0 deaths. Final policy: runs/st1_v8d/policy.pt, 240 iterations
from bc_v4 under lambda 0.995.

Night summary, 2026-11-04 (second half). Before the user's break: median 15 vs passive after 120 iterations. After:
st1_v8c took the waves from 13 to 16 and st1_v8d held them there; the last four evals vs passive have medians
15.5, 16, 16.5 and 17 with one game at 26, and vs unfair 14.5, 14.5, 16.5 and 16.5. The passive bot takes 20 to 24
in the same games, so the policy now gets about three quarters of what the scripted bot gets, from a clone that got
a third. No hider game in any of the 48 evals since lambda 0.995 (four runs, six eval points, two opponents, 12 games: 576
games). The gate of 20 per side is not met
(the median is 17, the top third of games pass it); denies are still 0; entropy is rising, not falling, so the
tripwire never fired. The plateau around 15 to 17 suggests the next gain is not more of the same: candidates are
stage 2 (vs easy..unfair, where the opponent contests last hits and denies matter), a larger batch per update, or
a clone that has seen the map edge so the policy stops needing the long horizon to avoid it.

## 2026-11-04 stage 2: st2_d2, the stage-1 policy vs the medium bot (`scripts/run_st2.sh`)

st1_v8d continued 60 iterations with `--difficulty 2`, lambda 0.995, watchdog; evals stay vs passive and unfair.
Iteration 10: training waves vs medium 18.0, 15.88, 19.88, 16.75, 16.75, 17.62, 19.12, 18.12, 16.0, 14.38 (mean
17.3, all but one game to the cap), denies 0, entropy 0.41 to 0.43. Eval vs passive [11, 15, 15, 17, 17, 18, 18,
18, 19, 19, 19, 25], median 18, 2 deaths; vs unfair [11, 11, 11, 13, 15, 15, 16, 18, 19, 20, 21, 23], median
15.5, 3 deaths. The medium bot does not contest the lane much more than the passive one yet; the harder stages
are where that changes.
Iterations 20 and 30: waves 11 to 30 averaged 16.0 (12.62 to 20.75), entropy 0.42 to 0.46, denies still 0. Eval at
20 vs passive [11, 13, 15, 17, 17, 17, 18, 18, 19, 20, 21, 26], median 17.5, 2 deaths; vs unfair median 15, 4
deaths. At 30 vs passive [13, 15, 15, 16, 16, 18, 18, 19, 19, 20, 21, 22], median 18, 0 deaths, no game under 13;
vs unfair [9, 12, 13, 14, 14, 15, 16, 17, 18, 18, 19, 21], median 15.5, 2 deaths.
Iteration 60 (end, 2 h 12 min): waves 31 to 60 averaged 16.8 (13.0 to 22.38), entropy 0.44 to 0.46. Evals: at 40
vs passive median 15.5 (1 death), vs unfair 16 (1 death); at 50 vs passive 16.5, vs unfair 17; at 60 vs passive
[12, 13, 14, 16, 17, 18, 18, 19, 19, 20, 20, 28], median 18, 0 deaths; vs unfair [7, 12, 14, 14, 15, 16, 16, 17,
19, 19, 21, 26], median 16, 1 death. Denies 0 throughout. Continues as st2_d3 vs the hard bot (difficulty 3).

## 2026-11-04 st2_d3: vs the hard bot (difficulty 3)

Iteration 10: training waves 18.0, 15.88, 17.12, 15.25, 17.25, 15.0, 15.75, 14.62, 22.25, 15.62 (mean 16.7; one
of 80 games ended early), entropy 0.46 to 0.47, denies 0. Eval vs passive [11, 14, 15, 16, 16, 16, 17, 17, 17,
19, 22, 28], median 16.5, 4 deaths; vs unfair [7, 11, 12, 13, 13, 15, 16, 16, 17, 17, 21, 23], median 15.5, 3
deaths. The hard bot, like medium, barely contests: 22.25 is the highest training wave of the project.
Iteration 60 (end): decile wave means vs the hard bot 16.7, 18.7, 17.3, 17.1, 16.6, 17.4; entropy 0.45. Evals vs
passive: at 20 median 17 (max 27), at 30 median 16.5, at 40 median 15, at 50 median 17.5 (max 29), at 60 [11, 12,
14, 16, 17, 19, 21, 22, 22, 22, 25, 27], median 20, 0 deaths. Vs unfair: 16.5, 14, 16.5, 16.5, and at 60 [12, 14,
15, 15, 17, 17, 17, 17, 19, 19, 19, 21], median 17, 2 deaths. The stage-1 gate (20 per side vs passive) is met
for the first time, at cumulative iteration 360 from bc_v4, by the policy trained against the hard bot. Denies
still 0 in every game. Continues as st2_d4 vs the unfair bot.

## 2026-11-04 st2_d4: vs the unfair bot (difficulty 4)

Iteration 10: training waves 19.75, 17.12, 20.38, 17.38, 17.88, 16.75, 19.38, 18.5, 18.0, 16.88 (mean 18.2), the
first early losses of stage 2 (3 of 80 games), entropy 0.45 to 0.47, denies 0. Eval vs passive [12, 15, 15, 18,
18, 19, 20, 21, 21, 21, 22, 23], median 19.5, 2 deaths; vs unfair [12, 14, 18, 19, 19, 20, 20, 21, 21, 21, 22, 24],
median 20, 0 deaths, the best unfair eval of the project and the first at the gate figure against the unfair bot.
Stopped by hand at iteration 28 (the user wanted the machine); not a collapse. Waves 11 to 28 stayed at 16 to 20.
Last complete eval is iteration 20 (in runs/st2_d4/eval_it0020_*). Resume: `scripts/run_st2.sh` with the stage
line changed to continue from runs/st2_d4/policy.pt or its pool checkpoints.

## 2026-11-05 st2_d4b: st2_d4 continued vs the unfair bot (`scripts/run_st2b.sh`)

Iteration 10: training waves 20.12, 17.0, 19.38, 17.25, 21.62, 19.12, 20.38, 17.75, 18.75, 16.62 (mean 18.8, all
80 games to the cap), entropy 0.45 to 0.47, denies 0. Eval vs passive [11, 13, 15, 16, 16, 17, 18, 19, 19, 22, 22,
28], median 17.5, 0 deaths; vs unfair [10, 14, 15, 16, 17, 20, 20, 21, 22, 24, 26, 26], median 20, 0 deaths. Second
eval in a row at median 20 vs the unfair bot.
Iterations 20 and 30: waves 11 to 30 averaged 18.4 (15.88 to 21.12). Eval at 20 vs passive [11, 12, 15, 16, 18,
19, 19, 20, 20, 21, 24, 31], median 19, 4 deaths (31 is the highest single game of the project); vs unfair
[14, 15, 16, 16, 16, 17, 19, 21, 21, 22, 23, 24], median 18, 5 deaths. At 30 vs passive [13, 14, 14, 16, 16, 17,
18, 19, 20, 21, 23, 24], median 17.5, 2 deaths; vs unfair [14, 16, 16, 17, 18, 19, 19, 20, 20, 20, 22, 25], median
19.5, 0 deaths. Evals vs unfair over the last four: 20, 20, 18, 19.5.
Iterations 40 and 50: wave 40 17.62, wave 50 18.0, entropy down to 0.37. Eval at 40 vs passive [12, 13, 15, 15,
15, 16, 18, 20, 20, 21, 21, 24], median 17, 5 deaths; vs unfair [8, 9, 9, 15, 16, 16, 17, 17, 17, 18, 18, 19],
median 17, 2 deaths. At 50 vs passive [13, 13, 13, 16, 16, 18, 19, 20, 21, 22, 22, 24], median 18.5, 4 deaths; vs
unfair [14, 14, 16, 17, 17, 19, 20, 21, 21, 23, 24, 25], median 19.5, 1 death.
Iteration 60 (end, 2 h 8 min): decile wave means 18.8, 18.8, 18.0, 16.7, 18.6, 19.0; entropy 0.38. Eval vs passive
[3, 13, 16, 18, 18, 19, 19, 20, 21, 21, 22, 28], median 19, 4 deaths, the passive bot at 6 to 26; vs unfair [11, 15,
17, 21, 21, 21, 21, 22, 23, 25, 25, 27], median 21, 0 deaths, the unfair bot at 11 to 25 (median 22) in the same
games. First eval above 20 against the unfair bot, and within one last hit of the unfair bot's own median.
Continues as st2_d4c (60 more vs unfair).

## 2026-11-05 st2_d4c: st2_d4b continued vs the unfair bot

Iteration 10: wave 10 at 15.88, entropy 0.35 (the lowest since stage 1, drifting down through the unfair stages).
Eval vs passive [11, 12, 14, 14, 15, 16, 16, 18, 23, 23, 23, 25], median 16, 2 deaths; vs unfair [10, 16, 17, 17,
17, 19, 19, 20, 20, 21, 23, 25], median 19, 1 death.
Iterations 20 and 30: wave 20 16.12 (entropy 0.32, the low point), waves 21 to 29 back to a mean of 18.1 with
entropy 0.35 to 0.38, wave 30 14.88. Eval at 20 vs passive median 16, vs unfair 15; at 30 vs passive [10, 11, 13,
14, 15, 15, 15, 16, 17, 17, 18, 22], median 15, 1 death; vs unfair [11, 12, 12, 13, 14, 14, 15, 15, 15, 16, 18,
18], median 14.5, 0 deaths. Three evals in a row below st2_d4b's final (21 vs unfair) while the training waves vs
the same bot sit at 15 to 19: either the 21 was a high draw or the policy is drifting. Plan: when this run ends,
re-evaluate st2_d4b and st2_d4c's final checkpoints on fresh games before choosing the stage-2 policy.
Iteration 60 (end, 2 h 7 min): decile wave means 18.2, 17.9, 17.8, 16.6, 17.0, 17.1 (down from st2_d4b's 18 to
19), entropy 0.35. Eval at 40 vs passive 18.5 / unfair 16; at 50 vs passive 19 / unfair 19.5; at 60 vs passive
[11, 15, 16, 18, 19, 19, 20, 20, 20, 22, 22, 23], median 19.5, 1 death; vs unfair [11, 11, 14, 14, 15, 16, 16, 17,
18, 19, 19, 23], median 16, 3 deaths. Sixty more iterations against the unfair bot gained nothing over st2_d4b:
the waves went down a point and the evals swung 14.5 to 19.5. Next: fresh 24-game evals of st2_d4b and st2_d4c
(`scripts/eval_pair.sh`) to pick the stage-2 policy on more than one 12-game draw.

## 2026-11-05 fresh 24-game evals: st2_d4b is the stage-2 policy

`scripts/eval_pair.sh`, 24 games per cell, half on each side (runs/evalx_*). st2_d4b: vs passive median 19.0
(10 to 25, 4 deaths), vs unfair median 19.0 (13 to 26, 2 deaths). st2_d4c: vs passive median 17.0 (12 to 25, 3
deaths), vs unfair median 17.0 (9 to 25, 7 deaths). The 12-game evals overstated st2_d4b's unfair figure (21) and
understated its passive one; on 48 fresh games it is two last hits ahead of st2_d4c on both bots with fewer deaths.
Stage-2 policy: runs/st2_d4b/policy.pt (st1_v8d + 60 vs medium + 60 vs hard + 28 + 60 vs unfair = 448 iterations
from bc_v4). Score so far: 19 last hits in five minutes against either bot, where the bots take 20 to 24 and the
human reference is 30 to 38; denies still 0.

## 2026-11-05 st1_abl: lambda alone suffices

bc_v4, `--lam 0.995`, the integer observer level (`DOTASIM_XP_LEVEL=0`), 12 iterations, watchdog on
(`scripts/run_night_1105.sh`). Waves 1 to 8: 6.25, 4.12, 7.12, 4.0, 5.62, 5.12, 8.38, 6.25, return 0.31 to 0.73,
entropy 0.48 to 0.53. Through the four-update window where every lambda 0.95 run from this clone fell to zero.
So the credit horizon is sufficient as well as necessary; the fractional level is a refinement, not a rescue.
Score from bc_v4: lambda 0.995 survives 3 of 3 (st1_v8, st1_v8r, st1_abl), lambda 0.95 0 of 5.
Waves 9 to 12: 8.38, 8.88, 7.75, 7.62. Eval at 10 vs passive [3, 4, 4, 5, 5, 6, 6, 7, 8, 8, 9, 10], median 6, no
game at level 1; vs unfair median 8. Same band as st1_v8 at its iteration 10 (median 4.5 to 6). Ended at 12 as
planned (28 min); the denies test st2_dn started 17:09.

## 2026-11-05 denies were impossible: the Lua attack resolver only searched enemy creeps

While the first denies run (st2_dn, deny weight 0.15) sat at 0 denies for three waves, a check of the action path
found the cause: `dotasim/env/lua/core.lua` `find_unit` searched `GetNearbyCreeps(FIND_RADIUS, true)`, whose
second argument means enemies only, so an attack order naming an allied creep never found its unit and was
counted as a `lua_mismatch`. The human demos deny in 32% of their attack labels (5,165 of 16,276 attack labels
in the v4 cache target an allied creep under half hp), so every clone learned the deny label, and every eval of
every policy has shown 0 denies, because the order could not execute. Fix (commit 1fa256c): the allied creep list
is searched too; a deny is then an ordinary attack order on an allied creep under half hp, which the engine
accepts. The three-wave run is kept as runs/st2_dn_nodeny; st2_dn restarted on the fixed Lua at 17:20
(`scripts/run_night_1105b.sh`: st2_dn, then stage 3 self-play as st3_a and st3_b). The first test of the fix is
whether `mean_denies` leaves zero in the training waves and `lua_mismatch` drops.
Stopped by the user at 17:19 before the restarted st2_dn had completed a wave (the empty run directory was
removed). Resume: `scripts/run_night_1105b.sh` as is (st2_dn vs unfair with the deny weight 0.15 on the fixed
Lua, then stage 3 self-play).

## 2026-11-05 st2_dn after the Lua fix: orders resolve, denies begin

Restarted 18:21 (st2_d4b + 60 vs unfair, deny weight 0.15, `scripts/run_night_1105b.sh`). Offline, both bc_v4 and
st2_d4b put the attack target on an allied creep under half hp in about 30% of their greedy attack decisions on
a recorded game (bc_v4 110 of 327, st2_d4b 107 of 356), and the recorded players deny 13 to 18 times per game, so
the intent was always there. Live, the server's Lua counters now read `mismatch=0` (previously 22 to 151 per
game): the allied orders resolve. Waves 1 to 4: last hits 19.38, 16.12, 19.25, 18.12; denies 0, 0, 0, 0.12 (the
first deny ever recorded on this harness). The rate is low because deny timing never had a gradient; the 0.15
weight now acts on a real signal.
Waves 5 to 10: last hits 20.0, 19.0, 19.0, 19.9, 19.1, 18.75, denies 0.12 to 0.25 per game; eval at 10: 0 denies
in all 24 games (vs passive median 18, vs unfair 18). Stopped at 10 for a mechanical check: `scripts/probe_deny.py`,
a scripted hero that walks to lane and attacks the lowest allied creep under half health, got denies 3 and 1 in
two 5-minute games vs passive (2 to 3 mismatches, both games ended early with the hero diving). So denies execute
on the fixed harness; the trained policy's near-zero rate is timing it never had a gradient for. Resumed as
st2_dn2 (runs/st2_dn/policy.pt + 60 vs unfair, deny weight 0.15), then stage 3 (`scripts/run_night_1105c.sh`).

## 2026-11-05 st2_dn2: denies run resumed (deny weight 0.15, vs unfair)

Iteration 10 (cumulative 20 with the weight): wave 5 at 23.12, the highest training wave of the project; wave 10
18.5; denies 0 to 0.25 per game in the waves. Eval vs passive [12, 16, 18, 18, 19, 20, 21, 21, 21, 23, 24, 27],
median 20.5, 0 deaths, one game with a deny; vs unfair [15, 17, 18, 18, 19, 20, 21, 21, 23, 24, 25, 26], median
21, 1 death, one game with a deny. Best 12-game evals so far on both bots; denies still near zero.
Iteration 20: wave 20 18.38 with 0.38 denies per game (the highest wave deny rate so far). Eval vs passive [13, 16,
17, 18, 18, 18, 18, 19, 19, 21, 23, 24], median 18, 1 death, two games with a deny; vs unfair [15, 15, 18, 19, 20,
20, 22, 22, 22, 23, 25, 25], median 22, 2 deaths, one game with a deny. Median 22 vs unfair matches the unfair
bot's own median in the same games.
Iterations 30 and 40: waves 16.62 and 17.88, denies 0 to 0.38 per game. Eval at 30 vs passive median 18.5 (two
games with a deny), vs unfair 19.5 (4 deaths); at 40 vs passive [14, 16, 16, 16, 17, 18, 19, 19, 22, 23, 23, 23],
median 18.5, 0 deaths, three games with denies (1, 1, 2); vs unfair median 21, one deny. After 40 iterations at
three times the deny weight, denies run about 0.3 per game: the weight is not the bottleneck. The attack order
has to be issued and held on an allied creep in the half-second before an enemy creep kills it, and the policy's
decisions are five frames apart with a move label most of the time; the deny timing has to be learned from a
reward that arrives once every few games.
Iteration 60 (end): decile wave means 19.0, 19.4, 18.4, 18.3, 19.9, 18.8; denies per game per decile 0.02, 0.09,
0.10, 0.17, 0.09, 0.05. Eval at 50 vs passive median 19 (0 deaths), vs unfair 17.5; at 60 vs passive [15, 16, 17,
18, 19, 19, 19, 20, 20, 22, 22, 23], median 19, 0 deaths, no game under 15; vs unfair [16, 17, 17, 18, 18, 18,
19, 19, 19, 19, 19, 20], median 19, 2 deaths, 0 denies. Verdict on the deny weight: 70 iterations at 0.15 left
denies at about 0.1 per game. Denies execute (probe: 3 and 1 per game for a scripted hero), the policy issues the
order in a third of its attack decisions, but the deny itself almost never lands. The remaining suspect is the
decision cadence: five frames per decision and a move label most of the time means an attack order on an allied
creep is cancelled by the next move before the attack lands, and the clone's deny timing was learned from
players whose orders were held. Last hits survive this because the same creep gets ordered again and again.
Worth a targeted fix later (hold an attack order until the attack lands, or an "attack and wait" action); not a
reward problem. Last-hit side effect of the run: evals held at 18 to 22 with 0 to 2 deaths, the same band as
st2_d4b. Stage 3 self-play (st3_a) starts from st2_d4b next.

## 2026-11-05 st3_a: stage 3 self-play, first 18 iterations

From st2_d4b: 60% of waves against itself, 20% against pool checkpoints, 20% against the unfair bot; 10-minute
games, evals at 5 minutes (`--eval-cap 300`), lambda 0.995, watchdog. Self-play waves 53.6 to 57.3 last hits
over 10 minutes (all games to the cap), pool waves 54.8 to 55.5, unfair-bot waves 31.8 to 42.5 with 1 to 4 of 8
games lost early; denies 0.06 to 0.38 per game; entropy 0.34 to 0.38. Eval at 10 vs passive [14, 15, 15, 16, 16,
17, 17, 18, 19, 19, 19, 21], median 17, 2 deaths; vs unfair [13, 14, 14, 17, 18, 19, 19, 19, 21, 21, 23, 25],
median 19, 1 death. No sign of the mutual-idling collapse that ended every self-play run before the canonical
frame fix. (A process check after a Claude session restart wrongly reported the run dead at iteration 18; the
chain, trainer and publisher were alive and the servers were between waves. Nothing was relaunched.)
Iterations 20 and 30: self-play waves 55 to 56, Valve waves 33 to 35 over 10 minutes with 1 to 3 of 8 lost early,
entropy 0.36 to 0.39. Eval at 20 vs passive median 17.5 (0 deaths), vs unfair 14.5 (3 deaths); at 30 vs passive
[12, 15, 15, 15, 17, 18, 19, 20, 20, 21, 21, 24], median 18.5, 1 death; vs unfair [15, 16, 16, 16, 16, 17, 17,
19, 20, 20, 21, 22], median 17, 0 deaths. Self-play is holding the stage-2 band in the 5-minute evals, not yet
raising it.
Iterations 40 to 60 (end, 5 h 10 min): self-play waves 52 to 57, Valve waves 32 to 41 over 10 minutes, entropy
0.36 to 0.39. Eval at 40 vs passive median 18.5 / unfair 19, 0 deaths in 24; at 50 vs passive 19 / unfair 17;
at 60 vs passive [13, 13, 15, 17, 18, 18, 19, 19, 19, 20, 20, 21], median 18.5, 0 deaths; vs unfair [13, 14, 14,
15, 17, 18, 19, 19, 19, 21, 24, 30], median 18.5, 0 deaths, one game at 30. Sixty iterations of self-play held
the stage-2 band (18 to 19 on both bots) with fewer deaths and no collapse, and did not raise it. st3_b (st3_a
continued) was stopped by the user at iteration 4 (waves 52 to 55) at 02:33 to play; resume from
runs/st3_b/policy.pt or runs/st3_a/policy.pt only on their word.

Standing of the project, 2026-11-06 02:35. Policies to choose from, all at 18 to 19 median last hits in five
minutes on 24-game tests or last evals: st2_d4b (stage 2, 19/19 on 24 games each), st2_dn2 (19/19 at its last
eval, deny weight run), st3_a (18.5/18.5, self-play, 0 deaths). The bots take 20 to 24; the recorded reference
players 30 to 38 with 13 to 18 denies. Open items, in the order they are worth doing: hold attack orders until
they land (denies, and probably last hits too); more games per update; a clone that has seen the map edge; the
dead v4 feature column 18.

## 2026-11-06 attack hold in the Lua, and the night chain

`core.lua` now holds a move order that arrives while an attack ordered within the last attack point (0.5 s for
Shadow Fiend, read from the bot, plus 0.15 s) is still winding up and its target is alive; a new attack order is
never held; `LUASTAT` gains `held=`. Probe (`scripts/probe_deny.py 2 300 alt`, a move order after every attack):
held 82 to 83 per game, denies 1 and 2, mismatch 1, no Lua errors; the plain probe (no moves) denies 2 and 1 with
held 0. The scripted hero dives and dies in every probe game, so these are mechanism checks, not rates. Night chain
(`scripts/run_night_1106.sh`): st2_hold = st2_d4b + 60 vs unfair with the deny weight 0.15 on the new Lua (the
direct comparison is st2_dn2, same settings without the hold: denies 0.1 per game, evals 18 to 22); st2_hold2 =
60 more; st3_c = self-play from st2_hold2, 60 iterations. About 9.5 hours.

## 2026-11-06 st2_hold and st2_hold2: the attack hold did not move denies

st2_hold (st2_d4b + 60 vs unfair, deny weight 0.15, attack-hold Lua): decile wave means 18.6, 18.8, 18.1, 18.8,
18.2, 18.2; denies per game per decile 0.10, 0.01, 0.01, 0.01, 0.04, 0.06; entropy 0.41. Evals (median vs passive /
unfair): 19.5/18, 18.5/19, 17.5/19.5, 21/21.5, 17.5/19, 20/17; denies 0 to 3 per 12 games. st2_hold2 (continued,
stopped by the user at iteration 24 at 15:31): deciles 18.7, 19.2, 20.1; evals 21/19.5 (1 death in 24) and
20/20.5 (2 deaths). Same band as st2_dn2 without the hold (18 to 22, denies about 0.1 per game). Holding the
swing changes nothing measurable, so the deny bottleneck is not the move cancelling the attack either: the
remaining candidates are target choice (which allied creep, at what hp) and the reward being too sparse to shape
timing at 8 games per update. Stage 3 (st3_c) did not start. Policies at the top of the band: st2_hold2
iteration 24 (runs/st2_hold2/policy.pt, 20/20.5 on its last eval), st2_d4b (19/19 on 24 games each).

## 2026-11-29 denies: the policy never chose them; a deniable feature and a distilled deny

`scripts/probe_targets.py` splits a checkpoint's target-pointer mass on every decision of 8 sampled games vs the
unfair bot. st2_hold2: a deniable allied creep (under half hp, hp at most the hero's attack damage) is present on
5.5% of decisions; there the policy attacks with probability 0.14 and points at the deniable creep 0.12 of that,
about 1.7% per decision, against 0.93 x 0.95 when a last hit is available. bc_v4 is no better (0.08 x 0.27, 2.2%),
so RL did not erase denying: the clone never learned it, and at about 2 sampled attempts a game PPO cannot find it.
Mass on targets the game refuses (allied creeps at half hp or more, the own hero) is 0.0002, so target masking
would change nothing. Ceiling (`force=1`: the same policy, but every deniable creep within 900 is attacked):
7.75 denies and 20.6 last hits a game (8 games), so timing and execution are fine and denying costs no last hits.
Caveat: this and every probe below ran after the feature change, so st2_hold2's untrained column-18 weights were live.

Changes. Unit feature 18 ('it attacks me', always 0 since v4 because the own hero's handle never matched) is now
'deniable', the allied twin of feature 15; LABELS_VERSION 5 (the v4 BC cache stored zeros there). Every checkpoint
from before today has untrained weights on column 18, so it no longer behaves exactly as it was trained (as an
eval or pool opponent); `scripts/deny_init.py` copies feature 15's input weights into 18. runs/dn_init =
st2_hold2 + that copy: 0.125 denies, 19.1 last hits (8 games), deny probability 2.6% per decision, barely moved.
`scripts/deny_distill.py`: 16 games with the forced deny (37,233 decisions, 1,752 with a deny target), then 400
Adam steps of cross-entropy to (attack, the lowest deniable creep within 900) on deny decisions plus 5 x KL to the
original on all others (final p(deny | deny state) 0.997, KL 0.002). runs/dn_distill unforced: **7.4 denies** and
17.1 last hits a game (8 games); on deny decisions attack 0.95 x target 0.97; when a last hit is available the
lasthit target share fell 0.99 -> 0.91. Whether the 2 last hits are a real cost is open (8 games); the night
chain starts with 24-game evals of dn_distill and dn_init.

Night chain `scripts/run_night_1129.sh`: evals; st2_deny = dn_distill + 60 vs unfair, deny weight 0.15 (compare
st2_hold, st2_dn2); st2_deny2 = +60; st3_d = self-play from st2_deny2, 60. The question is whether PPO keeps
the denies. tests/test_ppo_integration.py::test_full_size_update_budget fails on its hardcoded v3 dimensions
(16/24), stale since v4; untouched.

24-game evals (scripts/eval_pair.sh, runs/evalx_dn_*), median last hits / denies, vs passive and unfair:
dn_distill 18.5 / 5 and 18.5 / 6 (1 death each); dn_init 19 / 0 and 19 / 0 (2 and 3 deaths). Denying costs about
half a last hit, inside the noise. st2_deny iteration 1 (07:44 chain, 08:06 stage start): waves 17.0 last hits,
6.75 denies, entropy 0.40, no failures.

Chain result (done 16:51 2026-11-29, no collapses). PPO kept the denies and gained nothing else. 12-game evals at
iteration 60, median last hits / denies vs passive and unfair: st2_deny 19 / 5.5 and 18.5 / 5.5; st2_deny2 18 /
5.5 and 19 / 6; st3_d (self-play, 10-minute waves at 41 last hits, 14 denies) 19 / 6 and 17.5 / 5.5. Same
last-hit band as st2_d4b on 11-05: six continuations since then were flat. Against the bot in the same 24-game
evals (eval.json valve_last_hits), our median minus the bot's: dn_distill -2.5 / -1.5, dn_init -2.5 / -3,
st2_d4b -2 / -3. Denies may take a last hit or so off the unfair bot; 24 games cannot separate that from noise.

## 2026-11-30 last-hit ceiling: timing is not the cap

`scripts/run_lh_ceiling.sh`: st2_deny2, 8 sampled games vs unfair each, `scripts/probe_targets.py lh=T` (the policy
positions; whenever an enemy creep within 900 will be inside one hit T seconds from now, given the dps already on it,
a script attacks the lowest such creep). Mean last hits / denies a game: unforced 18.75 / 5.4; T=0 21.0 / 7.1
(103 forced decisions a game); T=0.5 21.0 / 6.1 (177); T=1.0 11.9 / 5.3 (245, swings too early). Unforced, when a
last hit is available the policy attacks with p 0.955 and points at the last-hittable creep 0.86 of that. A scripted
moment buys about 2 last hits (8 games, could be partly noise), not the 10+ to human level. A last-hittable creep is
in reach on only ~4% of decisions: the cap is how many chances the hero gets (position, wave state, the bot's denies
and kills), not taking them. Distilling last-hit timing would gain at most ~2.

## 2026-11-30 where the enemy creeps die

`scripts/probe_targets.py` now logs a creep-death ledger: a creep alive at one decision and gone at the next died,
unless it left above half hp (out of vision, `vision`, which also counts the same creep leaving and returning).
Our and the bot's last-hit/deny counter gains are matched to deaths of that side within 1.5 s (the counters lag the
death by a tick or more; matching per tick put 28 of 19 last hits under 'stolen'). The bot's attack target is
never visible (attack_target_handle 0 on the enemy hero), so 'stolen' = our hero was attacking it at the previous
decision, no counter claimed it: an allied creep (or tower) landed the kill. st2_deny2, 8 games vs unfair, per game:

Enemy creeps (~37 deaths): ours 19.0, stolen by our own creeps while we were attacking 11.4, bot denies 4.4,
creeps near (<900) 1.9, far 0.25. Our creeps (~37): bot last hits 16.75, our denies 6.0, failed deny attempts
(we were attacking, enemy creeps killed it) 8.0, near 6.0, far 0.5.

So the hero is next to almost every death (2 of 37 happen without it): position is not the cap, conversion is.
11 a game are lost to our own creeps' last blow while our attack is on the creep (too late, or a hit that left it
low and the creeps finished it; the ledger cannot tell which), 4 to bot denies. The naive scripted timer
(lh=0/0.5) recovered 2 of them. Next: an oracle that predicts when our hit lands (attack point + projectile flight
+ damage already in flight) to see whether the 11 are recoverable; if yes, distill it like the denies.

## 2026-11-30 last-hit oracles, and the 'human 30 to 38' reference was never human

Oracle modes in `scripts/probe_targets.py` (st2_deny2 positions, a script picks target and moment; 8 games vs unfair
each, mean last hits): oracle=L (hit lands after L + cooldown + walk + attack point + projectile flight, hp minus
dps x that time inside one minimum hit after melee armor) 19.6 / 17.1 / 17.75 at L = 0 / 0.15 / 0.3; sticky=1
(fire once, no-ops until the attack launches: no re-issued orders) 15.9 / 15.5, launch 0.66 s after the order;
discrete=1 (each attacker's next hits from its attack timer) 19.6 sticky, 20.1 / 17.5 plain. Sticky: ~30 launches a
game predicted lethal, ~16 last hits, so these scripts are wrong half the time and bound nothing; not a ceiling.
The hero throws ~44 attacks a game (enemy creeps: 23 low, 7 high hp; allied creeps 14), so it is not auto-attacking
the wave into our creeps' hands. An independent review found bugs in the first versions (attack launches classified
from the next decision's state, the oracle adding the attack point on top of the cooldown, the bot's counters frozen
in fog, raze orders counted as casts); fixed before the runs below. last_attack_time is on the game_time clock (all
33k measured ticks), not dota_time as worldstate.py says; attacks_per_second is an int32 in the proto, so creep and
tower rates (and feature 16) are truncated.

The reference. data/sf_mirror_v1 (the BC demos) is Valve bot vs Valve bot, difficulty 4, 10-minute cap. The '30 to
38 last hits' quoted since October as human is those bots at the END of 10-minute games. At dota_time 300 the same
demo bots have 6 to 25 (median about 17, first 12 games). Our 19 to 20 at five minutes is already at the demo
bots' level. What the demos have and our policies never had: games that end early on kills (t_end 359, 484, 485,
497 s in the first 12). Every eval of ours ends at the cap with 0 kills (24 games: 0 kills, 1 death); the policy
casts with probability 0.008 per decision though a raze is ready on 60% of decisions.

Launch follow-up, judged at the predicted impact (discrete sticky oracle, 8 games each). L=0: 19.1 last hits; of
the launches: 75 ours, 62 dead before impact, 35 alive after impact (38 hp left on average, more than one of our
hits), 40 died at impact to someone else, plus 95 orders whose creep died before the attack launched. L=0.25: 14.9;
alive-after-impact rises to 58 and dead-before-impact stays at 64. L=0.4 / 0.6 gave 13.1 / 9.5. More lead trades
late misses for early ones without lowering the total: creep damage arrives in lumps a script deciding every 0.17 s
cannot time. Two scripted errors in both directions, three prediction models flat: the last-hit line is closed.
With last hits already at the demo bots' five-minute level, the gap that matters is fighting.

## 2026-11-30 fighting: the policy never does, and a simple scripted fighter cannot either

st2_deny2, 10-minute games vs unfair (8 each). Unforced: 42.9 last hits, 16.9 denies (above the demo bots at 10
minutes, 26 to 42), 0 kills, 0.5 deaths; it casts ~15 razes a game (cooldown transitions), 0.125 hit the enemy hero
(hp drop over 40 within 1 s of the cast). The enemy hero is in vision on 46% of decisions (5 minutes); when visible
it is 500-1000 away 57% of the time, 1000-1500 35%, under 750 only 3% of all decisions. Scripted razes:
raze=1 (cast a ready raze when the enemy stands in its circle, then no-ops through the cast point) 5.9 casts a
game, 0.125 hits, 0 kills. hunt=1 (raze ready and hp over 40%: walk to that raze's range on the line to the enemy,
turn, cast): 1 hit a game at engage range 1300, 0.375 at 1800 and 2500, 0 kills. Skip reasons per game (hunt_r
1800): enemy not visible 1569 decisions, no raze castable 865, own hp low 168, too far 101, engaged 106. Blocking
the policy's own casts (save_mana=1): 13.4 hunt razes a game, 0.5 hits, 0 kills, no raze castable still 1122.
The scripts miss because the enemy walks out of the circle during the 0.55 s cast point and mana runs dry.
No teacher that deals damage, so no training was launched (distillation needs a teacher that beats the policy).

What a fight teacher needs, in order: predict the enemy's position at cast time (its velocity from the last
decisions), keep mana for a combo (two or three razes at one spot), engage only when the enemy is in range and
not under its tower, and count damage dealt (enemy hp lost) rather than hits. Reward: a win by the 1v1 rules does pay
+1 (the engine destroys the loser's fort, Instance reads the fort line; corrected after first writing it was a
draw), but no game of ours has reached one, and W_HP 0.1 for the whole hp difference is worth less than one last
hit (0.15): no dense term asks for a fight. Changing that is the part with collapse history (hiding), so pilot it short with the watchdog.

Second try, aim ahead (hunt + save_mana + lead=L: the enemy's velocity over the last decision times L sets the
aim point and the stand point). L=0.6: 12.1 razes a game, 0.9 hits, 135 damage (enemy hp lost within 1 s of a
raze), 0 kills; L=0.9: 9.8 razes, 0.25 hits, 18 damage, 0.25 kills (2 in 8 games, not from razes). Geometry
checked: 'facing' matches our direction of travel within 4 degrees (the negated and 90-minus conventions are 90
off), so the circles are where the script thinks. The unfair bot is out of the circle when the raze goes off on
over 90% of casts. A scripted raze teacher at this decision rate is not a cheap win; the fight phase needs its own
design (lockdown or chase by attacks first, combos at point blank, or reward-led discovery with a short pilot).

Correction and result (same day). The raze hit counter above read the enemy's hp on the tick the cooldown first
showed, after the damage had landed: hits were undercounted. Fixed (baseline = the previous decision's hp fraction
from ws.stats, which survives fog; a hit = a drop over 8% within 1 s). The probe also records the env's winner per
game now (the fort line: the 1v1 rules end the game on 2 kills or the tier-1 tower; the game-ending kill never
appears in the stream, so per-game kills/deaths undercount by one). 10-minute games vs unfair, 8 each:

| mode | razes | hits | raze damage | wins / losses / draws |
|---|---|---|---|---|
| policy (st2_deny2) | 15.9 | 1.1-1.9 | 184-218 | 0 / 2 / 6 |
| hunt lead 0.6 (engage 1800, hp > 40%) | 13.4 | 11.9 | 1667 | early ends in 5 (losses) |
| hunt lead 0.6 + no tower + hp > 70%, engage 1200 | 11.6 | 10.1-11 | 1413-1548 | 0 / 4 / 4 |

The aim-ahead hunt lands ~90% of its razes (the earlier '0.9 hits' was the counter), so a scripted raze teacher
can deal damage. It still loses more often than the policy: the unfair bot heals and wins the trades, and 0 games
were won. The policy itself loses a quarter of its 10-minute games to the unfair bot; the 5-minute evals (all
draws) never showed that. Distilling the hunt teacher would teach losing fights, so nothing was trained. The fight
phase needs a teacher that wins trades (combo when the bot is low or far from help, retreat after), or reward-led
discovery with a short watchdog pilot; the 10-minute win/loss record, not raze hits, is the measure.

Baseline for the fight phase, 24 games of 10 minutes vs unfair (st2_deny2, env winner): 0 wins, 4 losses (at 393,
399, 503, 597 s), 20 draws. So 1 in 6 games lost, none won; the 8-game '2 losses' was on the high side.

## 2026-11-30 duel teacher: engage only with an edge, retreat, chase

`probe_targets.py hunt=1 duel=1` on top of the aim-ahead hunt (save_mana, lead 0.6, no tower within 850): engage
only when the ready razes can kill (0.75 x raze damage by level summed >= enemy hp) or our hp fraction leads by
margin= and is over 0.6; after a single-raze poke, or when under 45% and behind, walk to our tier-1 tower for
3.5-4 s; chase=1 right-clicks and follows the enemy when it is under 35% and we lead by 0.1. 10-minute games vs
unfair, 8 each (W / L / D):

| variant | raze hits | raze damage | W / L / D |
|---|---|---|---|
| margin 0.15 | 0 | 0 | 0 / 0 / 8 (never had the edge) |
| margin 0 | 8.25 | 1193 | 0 / 1 / 7 |
| margin 0 + chase, engage 1200, hp > 50% | 7.1 | 1017 | 0 / 0 / 8 |
| margin 0 + chase, engage 1500, hp > 40% | 9.0 | 1348 | 0 / 0 / 8 |

Against the policy's 0 / 4 / 20 on 24 games. Deaths per game 0.25 (policy 0.6). Still no kills: the chase fires on
~10 decisions a game; the bot is rarely in vision under 35%.

Probe caveat: with games > 8 an instance plays several episodes and the probe has no per-episode reset; in hunt
modes cast_until / retreat_until carry the previous game's clock, so episodes 2+ idle. A 24-game duel run (0 / 2 /
22) is discarded; only 8-game batches below. Per game the probe now logs the enemy's lowest hp fraction (ws.stats,
which is 0 whenever the stream says the hero is not alive: a 0.00 with no enemy death is that glitch, not a kill)
and the enemy's deaths from player_deaths.

Duel (margin 0, chase, engage 1500, hp > 40%), four 8-game batches: 0 / 2 / 6, 0 / 2 / 6, 0 / 1 / 7, 0 / 0 / 8; with
dive=1 (the chase follows an enemy under 25% into its tower when we are over 50%) and no post-poke retreat when the
enemy is under 35%: 0 / 0 / 8, 0 / 1 / 7. Policy batches: 0 / 4 / 4 here plus 0 / 4 / 20 earlier. Totals: duel 6
losses in 48 (12.5%), policy 8 in 32 (25%); wins 0 everywhere. The duel teacher takes the enemy to 0.3 or lower in
most games (0.02 to 0.3 typical; the policy's minimum is 0.74 to 0.95 in 7 of 8), but the enemy dies 0 times in 48
games: it walks out of vision and heals. Levels 7-8 at 10 minutes, razes at level 2 each (222 from the abilities
tuple; skill order would give more by level 8, unverified). Last hits 31-39 (policy 36-43).

Where this leaves the fight phase: a scripted teacher that pressures well and loses less, but never kills, so it
cannot produce the +1 the terminal reward pays; distilled alone, the pokes are paid only through the potential-based
hp difference, which the bot heals back to zero, while the last hits they cost are kept. Options for the user:
distill the duel teacher and run a short PPO pilot anyway (measure 10-minute W/L on 8-game batches), or a reward
pilot first (a kill or damage term), or teach finishing (requiem, items, or chasing out of vision).

## 2026-12-01/02 duel distill + PPO pilot; what a loss is; the flee rule

User away 3 days ("run and make decisions"). All numbers: 10-minute games vs unfair, 8-game batches.

**Duel distill.** `scripts/fight_distill.py` with the duel teacher, 16 games collected (66,029 decisions, 7,706
taught: 2,406 none, 4,999 move, 144 attack, 157 cast). The first 400-step train never learned the casts (p(cast) on
teacher casts 0.00-0.28 across checkpoints: 2-3 casts per 128-row batch), so casts are now oversampled to a quarter
of each taught batch, 1000 steps: p(cast) 0.75 on the training rows, KL elsewhere 0.08. Held out (train on c1,
score c2): 0.33 against 0.88 in-sample, so partly memorised, still ~40 x the policy's 0.008.

| checkpoint | games | losses | last hits | raze hits/game |
|---|---|---|---|---|
| st2_deny2 (base) | 48 | 9 (19%) | 39.6 | 0.9-1.1 |
| fight_distill | 24 | 6 (25%) | 30.7 | 3.7 |
| fight_pilot (20 PPO it. from it, cap 600) | 24 | 5 (21%) | 31.5 | 2.3 |

The distill cost ~9 last hits and moved nothing; PPO under the default reward wore the casts back down (3.7 -> 2.3
hits), as expected: hp shaping is worth less than one last hit and nothing pays a kill. Pilot iteration outcomes
vs the bot: 0 wins, 1-5 losses per 8. Earlier arm comparisons (policy 8/32, duel teacher 6/48) were never
distinguishable at these sizes: separating 12.5% from 25% takes ~150 games per arm.

**What a loss is.** The pilot's iteration-10 eval lost 5 of 12 to the *passive* bot (difficulty 0) too, so losses
were not fights. The probe now prints `per_game_end`: on the last tick (the ending death never reaches the stream)
and the last time we were under 30% hp: own hp, own and enemy tier-1 tower hp, distance to the enemy hero and its
tower. 48 base games: all 9 losses are the second death of our hero, at 2-14% hp, 550-830 from the enemy SF (its
long-raze circles) or with it in fog, far from both towers; our tower was at 59-96% in every one. No game was lost
to the tower. Non-lost games show the same near-deaths (3-13% hp at 470-900 from the bot). `on:` (units whose
attack_target_handle is us) was always 0: that field is not filled for these units, ignore it.

**Flee rule** (`probe_targets.py flee=F`): under F hp walk to our fountain until over 80%. 48 games each:

| arm | losses | deaths/game | last hits |
|---|---|---|---|
| base | 9 (19%) | 0.58 | 39.6 |
| flee=0.35 | 2 (4%) | 0.21 | 42.0 |
| flee=0.5 | 1 (2%) | 0.15 | 40.0 |

Walking home removes most losses and costs no farm (dying cost more). This is the first intervention in the fight
line that moved W/L; it is defence, not fighting. Next: distill flee=0.5 alone (it overrides 1-2 stretches a game,
so far less than the duel teacher did) and probe the student unforced.

**Flee distill** (`scripts/run_flee_distill.sh`, TEACHER="flee=0.5" for fight_distill.py): 16 games over st2_deny2,
3,991 taught decisions (all moves home), 1000 steps, p(move) on them 0.995, KL elsewhere 0.01. Student unforced,
48 games: 1 loss (2%), deaths 0.21/game, last hits 34.8 (base 39.6). The cost sits in a few games where it went
home and barely came back (4, 9, 16, 20 last hits, no deaths): the teacher's hysteresis (flee under 50%, return
over 80%) is hidden state, so between 50% and 80% the labels look contradictory. Next: 20 PPO iterations from the
student (runs/flee_pilot, cap 600 vs unfair): fleeing has value under the existing reward (a loss is -1 and ends
the farm), casts never did, so PPO may keep it and fix the stay-home games.

**Flee pilot** (runs/flee_pilot: 20 PPO iterations from the flee student, cap 600 vs unfair, default reward):
training games lost 12 of 160 (duel pilot: ~35%), both evals vs unfair 12/12 draws. Probe, 48 games: 3 losses (6%),
deaths 0.23/game, last hits 35.4 (worst game 18; the student's 4- and 9-last-hit games are gone). PPO kept the
fleeing but did not win back the farm. By the reward's own accounting that is expected: a loss is -1, about 7 last
hits, so 15 fewer losses per 100 games is worth ~1 last hit a game.

| | losses / 48 | deaths/game | last hits |
|---|---|---|---|
| base st2_deny2 | 9 | 0.58 | 39.6 |
| flee rule 0.5 | 1 | 0.15 | 40.0 |
| flee student | 1 | 0.21 | 34.8 |
| flee student + 20 PPO | 3 | 0.23 | 35.4 |

**Where the student's farm goes** (probe `home_s_per_game`: seconds a game within 3000 of our fountain, including
the walk out at the start; `flee_up=` sets the release level). 24 games each:

| | losses | last hits | seconds in base |
|---|---|---|---|
| rule flee=0.5, release 0.8 | 0 | 42.1 | 37 |
| rule flee=0.5, release 0.5 | 0 | 39.7 | 23 |
| flee student (release 0.8 labels) | 1 | 37.5 | 58 |

The student spends ~20 s a game longer in base than its teacher: the 50-80% hysteresis is hidden state. Next:
runs/flee_distill2, distilled from the release-0.5 rule, whose labels depend only on hp.

**Flee student 2** (runs/flee_distill2/policy.pt: TEACHER="flee=0.5 flee_up=0.5", 16 games, 2,532 taught moves,
1000 steps). Unforced, 48 games of 10 minutes vs unfair: **1 loss (2%), deaths 0.25/game, last hits 40.7, denies
18.2, 26 s a game in base**. Base st2_deny2 on the same measure: 9 losses (19%), 0.58 deaths, 39.6 last hits. The
hp-only labels fixed the student's stay-home cost; this checkpoint replaces st2_deny2 as the best policy. Still 0
wins: every non-lost game is a draw at the cap.

Correction (same day): a second probe of flee student 2 (3 x 8 games, with the new gauges, which only read) lost
4 of 24, against 1 of 48 the first time. Pooled: 5 of 72 (7%). Pooled base (st2_deny2 and the policy batches
since 11-30): 21 of 104 (20%). The flee gain is real but nearer 20% -> 7% than 19% -> 2%. New probe gauges:
`flee_compliance` (policy's p(move within one direction bin of home) on alive decisions under 50% hp; student 2:
0.76, 0.68, 0.66) and `deaths_incl_final` (player_deaths plus the unseen game-ending death; student 2: 0.38-0.63).
