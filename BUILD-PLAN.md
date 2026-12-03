# Vibration Trend Classification — Build Plan

Competition: `u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08`
($20, $0 fee, closes 2026-12-06 22:00 CST, 6335 entrants, 10 hidden tests x 1.2s, Python 3.13 stdlib only, entrypoint `main.py` at repo root; checker: label must match, onset within 4 days of the bracket around true onset.)

## What the data looks like (from the 8 public examples)
- Input: `{"timestamps": [...days...], "values": [...]}`; output `{"label": ..., "onset_time": ...}`.
- Values are bimodal in log space: a tight low "floor" cluster (~0.02–0.12, machine inactive) vs an active baseline (0.17–78). Floor readings are interleaved, sometimes in long runs (dev-3: first 18 readings floor → active span only 5.2d → insufficient_data).
- Reference onset is exactly the midpoint of the two readings bracketing true onset (verified on dev-1/4/6/7) → estimate onset as that gap midpoint.
- Reference labels: dev-1 sustained_rise (8→78), dev-2 no_change (14.5→16.2 drift), dev-3 insufficient_data, dev-4 step_stable (1.0→1.22, small +0.23 log step), dev-5 no_change, dev-6 step_stable (6.4→26), dev-7 spike_recovery (0.25→~0.5 peak→0.33), dev-8 no_change.
- Noise is small on log scale (dev-4 step is only ~4.6 sigma), but weekly cycles can swing log values by ~0.5 → use medians over >=7-day windows, never single readings.

## Algorithm (all on log values of active readings)
1. Floor detection: 1-D 2-means on log values. Lower cluster = floor iff n>=2, centre separation >=0.8 log, lower log-std <=0.5, gap between clusters >=0.25 log. Else all readings active.
2. Glitch removal (for fitting only; glitches still count for rules A/B): a clean active reading deviating >0.9 log from the median of up to 3 neighbours on BOTH sides is a glitch.
3. Rule A: <15 active readings (floor excluded, glitches counted) → insufficient_data. Rule B: active span <14d → insufficient_data.
4. Changepoint scan on clean active series: for each split with >=6 readings before spanning >=10d and >=7 after spanning >=14d, step score = |median_after - median_before| / pooled sigma. Best split = candidate onset.
5. Model selection at best split:
   - No significant step (|d| < max(0.18, 3.5*se)) → check global rise: Theil–Sen slope x span; clear sustained rise → sustained_rise, onset = best constant+linear break; else no_change.
   - Step significant → look at post segment: strong positive slope with end level >> start level → sustained_rise; else split post segment at best recovery point: mid clearly elevated and post-recovery level within max(0.25, 3*sigma) of pre level → spike_recovery; else step_stable.
   - Spike needs >=3 elevated readings spanning >=2 days.
6. Rule C (tail): a departure only at the very end with 2–5 elevated clean readings and (last active t − midpoint(last pre-departure, first tail)) < 7d → insufficient_data. Restart transient (early elevation decaying), return to an earlier high regime, or a lone glitch never trigger C. Any change whose post-onset group has <7 readings or spans <14d → insufficient_data (confirmation requirement).
7. Restart transient: first 1–3 clean readings elevated >0.5 log above the median of the next ~7 readings and decaying → excluded from fitting (kept for counts).
8. Onset = midpoint between last pre-change and first post-change clean active readings (clamped inside input time range).

## Files
- `main.py` — the whole program (stdlib only, deterministic, no I/O besides MAKEFUN_INPUT_DIR/MAKEFUN_OUTPUT_DIR, one .in file per run).
- `README.md` — description + 3 live make.fun badges.
- `LICENSE` — MIT.
- `BUILD-PLAN.md` — this file.

## Verification
- Local harness: run `python3 main.py` per dev case with MAKEFUN_INPUT_DIR/MAKEFUN_OUTPUT_DIR set, then `node <kit>/examples/reference/checker/main.ts <in> <ref.out> <my.out>` per case. Target 8/8 (100 pts).
- Determinism: run twice, `diff` outputs byte-identical.
- Timing: each case < 1.2s (n <= 30000, algorithm is O(n^2) worst case on splits — keep splits O(n) with prefix medians or cap candidate splits; verify with a synthetic 30000-point case).
- Then `grade-local --driver process` from the kit for the official dev score; compare with baseline via `--baseline` if the kit offers one.

## Results (2026-12-03)
- Dev: **8/8 pass, 100 points** (dev-1 sustained_rise 40.27 vs ref 42.0869; dev-4 step_stable exactly 74.088; dev-6 step_stable exactly 50.9925; dev-7 spike_recovery 38.7081 vs ref 38.9931).
- Synthetic hidden-test-style suite (14 cases, same generator style): **13/14**. Only miss is an extreme log-quadratic accelerating rise (onset 52.1 vs true 35; label correct) — the level barely moves in the first 10 days, below the cycle noise. All labels correct in all 14.
- Determinism: two runs byte-identical.
- Timing: 30,000-reading case in ~0.6 s (cap 1.2 s); onset 1799.03 vs true 1800.
- grade-local: see run output below (kit ships no baseline bot; `--baseline` has no house baseline to compare against for this pack kit).
- grade-local official (2026-12-03, `--driver process`, worktree): **score 100, tests 8/8, 100 of 100 points** (dev-1..4: 13 each; dev-5..8: 12 each), L1 regrade reproduced byte for byte. `--baseline` re-grades the same entry flagged as a baseline (also 100) — the kit ships no separate house baseline to beat. Note: grade-local needed a real Python 3.13; installed standalone 3.13.18 to `~/python313` (this machine only had 3.12; no docker).
