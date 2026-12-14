# Difficulty adjustment as a feedback loop

Junwen Mao

A simulation study of Bitcoin's 2016-block retarget and two Bitcoin Cash rules, cw-144 and ASERT, under a shared Poisson mining model. The question is dynamical: when hash rate drops, rises, or oscillates, how do the three feedback laws differ in block-time deviation, recovery time, and oscillation?

The full note is [`REPORT.md`](REPORT.md) ([PDF](REPORT.pdf)). It is written for someone who works on proof-of-work difficulty adjustment. It is not a reproduction of a security proof, and it is not a bit-level client. Section 6 of the report lists, for each rule, what is taken from the public specification and what is simplified (real arithmetic instead of 256-bit integer targets, no compact `nBits`, an ASERT anchor at the origin of the experiment rather than a mainnet checkpoint).

## Why this is a control problem

A proof-of-work chain does not know the number of miners. Difficulty is the estimate that keeps the mean block time near ten minutes. Persistence and liveness in the Bitcoin backbone analysis are proved at a fixed difficulty, with the block rate bounded relative to network delay (Garay, Kiayias, and Leonardos, EUROCRYPT 2015). If difficulty stays high after miners leave, confirmations slip in wall-clock time: liveness fails on the clock even though the chain is still growing in blocks. If difficulty stays low after miners arrive, blocks come faster than the delay bound, forks increase, and a confirmation counted in blocks is less accumulated work than the protocol intended.

How quickly difficulty may move is part of the same tradeoff. Garay and Shen (ePrint 2021/143) analyse Bitcoin Cash's per-block recalculation (SMA and ASERT) and show that Bitcoin's epoch arguments do not transfer; the smoothing parameters used in practice are shorter than those for which their bounds are negligible, and ASERT tolerates larger miner fluctuations than SMA in the regimes they evaluate. Garay, Kiayias, and Shen (ePrint 2026/1116) construct a protocol that adjusts difficulty in constant time, using parallel chains and approximate agreement. This repository does not implement those proofs or that protocol. It measures the block-rate response of the three deployed controllers.

## The three laws

The mean inter-block time is `600 * D / h` seconds, with difficulty `D` and relative hash rate `h`.

- **Bitcoin 2016.** Hold difficulty for 2016 blocks. Retarget from the 2015-block timestamp gap against a 14-day target, with a factor-of-four clamp. This is `GetNextWorkRequired`.
- **BCH cw-144.** Every block, estimate hash rate from chainwork over the median-of-three window specified on 13 November 2017, and clamp the timespan to `[72, 288] × 600` seconds.
- **BCH ASERT.** The absolute schedule `next_target = anchor_target * 2^((time_delta - 600*(height_delta+1))/172800)`, evaluated in floating point. Log-difficulty error has conditional expectation `y + α(1 - e^y)` with `α = ln 2 / 288`.

Disturbances: constant hash rate; a permanent drop to 1/4 and a permanent rise to 4, at day 56; square waves of period 4 days and 16 days between hash rates 2 and 1/2. The analytical section checks the gamma expectation of an unclamped Bitcoin retarget, the ASERT one-step identity, and the cw-144 clamp identity `D = 1/2` on the first update of a cold factor-of-4 drop.

## How to run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 -m pytest -q
python3 -m powdaa
```

The seeded run uses seed `20261214`, 30 replications, and numpy 1.26.4, because the `Generator` stream is part of the result. Tables go to `results/tables/`, figures to `results/plots/`. `python3 -m powdaa --report-only` rebuilds the note from `results/summary.json`.

## Measured results

These lines are written by `python3 -m powdaa` from `results/summary.json`. They are not transcribed by hand.

<!-- BEGIN NUMBERS -->

- Drop to 1/4, Bitcoin 2016 median block-time recovery: 56.24 days (IQR 54.53 days to 56.78 days; 0 of 30 censored).
- Drop to 1/4, BCH cw-144 median block-time recovery: 2.63 days (IQR 2.49 days to 2.71 days; 0 of 30 censored).
- Drop to 1/4, BCH ASERT median block-time recovery: 8.72 days (IQR 8.11 days to 9.20 days; 0 of 30 censored).
- Rise to 4×, Bitcoin 2016 median block-time recovery: 4.35 days (IQR 4.24 days to 4.38 days; 0 of 30 censored).
- Rise to 4×, BCH cw-144 median block-time recovery: 0.93 days (IQR 0.92 days to 0.95 days; 0 of 30 censored).
- Rise to 4×, BCH ASERT median block-time recovery: 4.37 days (IQR 3.93 days to 4.65 days; 0 of 30 censored).
- Square wave, 4-day period, Bitcoin 2016 normalized block-time gap: 1.227 (IQR 1.166 to 1.323).
- Square wave, 4-day period, BCH cw-144 normalized block-time gap: 0.845 (IQR 0.803 to 0.893).
- Square wave, 4-day period, BCH ASERT normalized block-time gap: 1.177 (IQR 1.146 to 1.231).
- Square wave, 16-day period, Bitcoin 2016 normalized block-time gap: 1.717 (IQR 1.524 to 1.916).
- Square wave, 16-day period, BCH cw-144 normalized block-time gap: 0.141 (IQR 0.137 to 0.150).
- Square wave, 16-day period, BCH ASERT normalized block-time gap: 0.694 (IQR 0.684 to 0.703).

<!-- END NUMBERS -->

Recovery is the time until the 144-block mean interval is inside ±20% of 10 minutes for 36 consecutive windows. The normalized gap is the difference in mean block time between the low-hash and high-hash halves of the square wave, divided by the gap a fixed difficulty of 1 would produce. Details, standard errors, and the analytical checks are in the report.

## Limitations

The delay is zero, so a stretch of fast blocks is scored only as a deviation from ten minutes, not as an orphan rate. There is no timestamp adversary and no miner who turns hash power on and off in response to the difficulty path. Real-valued difficulty omits compact-target rounding. A faster recovery in this model is not a proof of security; the Garay–Shen analysis is about that gap, and this simulator does not close it.
