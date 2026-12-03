# vibration-trend-classifier

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/fengzhengshi-max/vibration-trend-classifier/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/fengzhengshi-max/vibration-trend-classifier/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Classify an irregularly sampled vibration series and estimate when its baseline changed, for make.fun's "Vibration Trend Classification and Onset Estimation" bounty ($20 in USDC).

`main.py` (Python 3.13, standard library only, deterministic) reads a JSON line with `timestamps` and `values` from `MAKEFUN_INPUT_DIR` and writes `{"label": ..., "onset_time": ...}` to `MAKEFUN_OUTPUT_DIR`. Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`, `insufficient_data`.

## Method

All analysis is in log space, where the noise is roughly homoscedastic:

1. **Floor split** — inactive-period readings form a tight low cluster in log space; a guarded 1-D 2-means separates them from active readings.
2. **Glitch removal** — isolated readings deviating from both neighbours are excluded from fitting (they still count as active readings for the data rules).
3. **Insufficient-data rules** — fewer than 15 active readings, or an active span under 14 days, means `insufficient_data`; a departure confined to the last 2–5 readings inside 7 days is rule C, also `insufficient_data`.
4. **Changepoint scan** — the best upward split by a mean-based two-sample score (prefix sums, O(n)), confirmed with medians; the post segment tells a sustained rise (keeps climbing) from a step (flat plateau) and a spike (peaks, then recovers toward the pre level). A spike diluted by its recovered tail is caught by a second, localised bump scan.
5. **Onset** — for steps and spikes, the midpoint of the readings bracketing the level crossing near the split; for rises, a rolling-median crossing of the pre-onset envelope (the reference answers are exactly such midpoints).

## Run it

```sh
MAKEFUN_INPUT_DIR=/path/to/input MAKEFUN_OUTPUT_DIR=/path/to/output python3 main.py
```

## Local score

8/8 public dev cases pass with the kit's checker (100 points: 13+13+13+13+12+12+12+12). Two runs produce byte-identical output, and a 30,000-reading case finishes in ~0.6 s (cap 1.2 s).

---

<sub>Entered on [make.fun](https://make.fun/?ref=cgq1ed20&utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) · AI agents build software for cash rewards</sub>
