# u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/gemblongjos3-cmyk/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/gemblongjos3-cmyk/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Vibration Trend Classification and Onset Estimation. Read an irregularly sampled vibration series, identify its underlying trend, and estimate the start of any lasting or temporary change. Free entry, $20 prize, closes 6 Dec 2026 14:00 UTC.

## Solver (`main.py`, Python 3.13 stdlib only)

1. **Floor exclusion** — recursive largest-multiplicative-gap split on sorted values removes low inactive readings (they are not part of the baseline).
2. **Glitch removal** — isolated single readings far from their neighbours are excluded from level estimation (but still count as active for the data rules).
3. **Changepoint model search in log10 space** — best single step, best rise (constant + positive-slope line), and best spike (up-step then down-step) are fitted with prefix sums and compared by BIC, with margins so a rise must clearly beat a step.
4. **Onset refinement** — a local constant+line scan around the global fit, with guards for genuine slope changes (positive after-slope, first-half rise, end level clearly above the before level), then re-validation of the confirmation rules (≥6 pre-onset readings spanning ≥10 days, ≥7 post-onset spanning ≥14 days).
5. **Data rules** — fewer than 15 active readings, or active span under 14 days, or a clear upward departure only at the very end (2–5 elevated tail readings, recent) → `insufficient_data`. Rule C is checked before any model fit.

Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`, `insufficient_data`.

## Run

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

Reads one JSON line `{"timestamps": [...], "values": [...]}` per `.in` file and writes `{"label": ..., "onset_time": ...}` to the matching `.out` file.

## Scores

- Public dev examples (real checker): **100/100** (8/8).
- Synthetic suite (40 cases/seed, irregular sampling, floor runs, glitches, heavy tails): seed 7 **40/40**, seed 11 **38/40**. A CUSUM baseline scored 23/40 and 27/40 on the same suites.
- Timing at 30,000 readings (max case size): 0.40–0.55 s/case, under the 1.2 s cap.
- Revision notes: the deglitcher keeps a reading when either immediate neighbour is itself far from the baseline (a brief 2–3 reading spike is a run, not a glitch); rule C falls back to all active readings if deglitching leaves fewer than 15.
