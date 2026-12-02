# ConfPark
**Adaptive Conformal Risk Envelopes and Occlusion-Aware Speed Shielding for Automated Parking with ADAS-Grade Emergency Intervention**

Pure Python (numpy + matplotlib). One file: `confpark.py`.

```bash
pip install numpy matplotlib
python confpark.py --episodes 100 --cal 120 --out results            # classical methods, ~80 s on 1 CPU
python confpark.py --episodes 100 --cal 120 --ml --out results       # + feature selection + model training, ~3 min
```
Outputs: `results/summary.json`, `results/episodes.csv`, `fig_safety_efficiency.png`, `fig_coverage.png`, `fig_scenario.png`.

## What is implemented
| Layer | Implementation |
|---|---|
| Planner | Hybrid A* (aisle approach, avoids a static obstacle) + Hermite analytic expansion + analytic reverse-in (arc + straight), collision-validated |
| Control | Pure pursuit with cusp handling, speed profile, steering-rate / accel limits, 0.2 s latency |
| Perception | Ray-cast occlusion by parked cars, noisy detections, dropouts, constant-velocity Kalman tracker |
| Uncertainty | Per-horizon (0.4-2.8 s) conformal radii calibrated on logged drives; static split-CP vs Adaptive Conformal Inference (ACI) with online pool augmentation, state carried across a drive session |
| ADAS | Latency-aware AEB-style speed limiting on conformal pedestrian discs vs predicted ego swept footprint |
| Occlusion shield | "Phantom pedestrian" corridors at every occluded gap; speed capped so the car can still stop |
| Benchmark | 6 methods x 2 conditions (in-distribution / erratic pedestrians) x 100 paired episodes, Wilson CIs |

## Results (100 episodes per cell, seed-paired)
| Method (shifted peds) | Collision % | Time (s) | Coverage |
|---|---|---|---|
| No ADAS | 25 | 19.3 | - |
| Deterministic AEB | 22 | 19.7 | - |
| Fixed 0.8 m margin | 2 | 24.6 | - |
| Static CP (alpha=0.05) | 4 | 24.0 | 0.92 |
| ACI-CP | 3 | 24.1 | 0.92 |
| ACI-CP + occlusion shield | 1 | 47.5 | 0.92 |

## Honest reading of these numbers (read before writing a paper)
* Deterministic AEB barely helps: most conflicts start at <1.5 m after emergence from occlusion.
* A hand-tuned 0.8 m margin gives 2% collisions in 24.6 s, which is as good as conformal. `--pareto` sweeps both (fixed margin 0-1.4 m, alpha 0.2-0.01, `results/fig_pareto.png`): the fixed-margin and conformal curves overlap within the confidence intervals. Conformal's value is a **tunable, coverage-calibrated knob** (static CP: alpha 0.2 -> 12% collisions in 22.5 s, alpha 0.01 -> 0% in 26.7 s) and not dominance over a well-tuned fixed margin. Claim only that.
* Coverage targets 0.95 but empirical coverage is 0.92-0.96: the score samples are autocorrelated and tracks are short, so guarantees are approximate. Report this.
* The occlusion shield is the safest but slows the car ~88% of the time, and its benefit depends on my pedestrian model: pedestrians yield to a car moving < 1 m/s within 1.5 m. Sensitivity to this assumption MUST be studied (remove/vary it).
* The simulator is a 2-D kinematic model, not CARLA/real data. Needed for publication: CARLA or logged-data validation, MPC/learned-planner baselines, more lots/slot types (parallel, angled), ablations, significance tests.

## Novelty check (what I could and could not verify)
A web scan (Dec 2026) found separate work on: CBF/MPPI shields for parking with pedestrians, Hybrid A*+MPC parking, probabilistic shields for parking-lot pedestrians, conformal prediction for perception/risk, and patents on conformal ultrasonic classification. I did **not** find a paper combining adaptive conformal pedestrian envelopes + occlusion phantom shielding + AEB inside an automated-parking pipeline. **I cannot guarantee no one has published this.** Before committing, search Google Scholar, IEEE Xplore, Scopus, arXiv and Google Patents with: `conformal prediction` AND (`automated parking` OR `valet`) AND (`occlusion` OR `pedestrian`), `adaptive conformal inference` AND `autonomous vehicle` AND `emergency braking`, and discuss with your guide.

## Suggested paper outline
1. Introduction  2. Related work (above)  3. Problem + system architecture  4. Conformal envelopes + ACI  5. Occlusion shield  6. Experiments (Pareto fronts, shift robustness, ablations)  7. Limitations  8. Conclusion


## Learning module (`learn.py`, enabled with `--ml`)
| Component | What it does |
|---|---|
| Feature bank | 16 candidate features per tracked pedestrian (speed, accel, turn rate, track age, distance/closing speed to ego, distance to row mouth, filter covariance, ...) plus one pure-noise decoy (`canary_noise`); `ego_heading` is a proxy for manoeuvre phase |
| **Shadow-feature stability selection** | Boruta-style shadow columns x bootstrap stability, resampled by whole drives (no leakage). Keeps a feature only if its held-out permutation importance beats the best shadow **and** a 1% effect floor (1% of validation MSE) in >= 70% of 14 rounds. Without the floor the shadow importances clip to 0 and the test reduces to 'importance > 0' |
| GBM residual corrector | Own numpy gradient-boosted trees (depth 2) learn the error of the Kalman forecast, per horizon and axis |
| **Difficulty model + normalised conformal** | A second GBM trained on cross-fitted out-of-fold errors predicts how hard a pedestrian state is; conformal scores are divided by it, so the radius is `sigma_hat(x) * q`. Adapts per pedestrian instead of one global margin |
| Protocol | Train drives (seeds 20000+), calibration drives (10000+) and benchmark drives (1000+) are disjoint; held-out drives used for the accuracy report |

Outputs: `results/ml_report.json`, `results/fig_ml_selection.png`.

**Measured (re-run with the hardened selector):** 5 of 16 features kept (`speed`, `vx`, `track_age`, `closing_speed`, `vel_cov`); `canary_noise` rejected. Held-out forecast MAE vs Kalman improves 9-15% at 0.4-2.0 s (0.46 -> 0.40 m at 1.2 s), 5% at 2.4 s and not at all at 2.8 s. **Ablation:** using all 16 features gives about the same MAE up to 2.0 s but is better at 2.4-2.8 s (0.85 vs 1.01 m), so the selected set loses long-horizon accuracy (it drops `d_ego`, `since_update`); closing-loop planning only uses up to 2.8 s, so this is a known limitation. Difficulty-vs-error correlation is 0.40-0.52.

**Honest finding:** in closed-loop parking the learned methods did NOT clearly beat plain ACI-CP (collisions 4-7% vs 3-7% without the shield, similar time; coverage 0.91-0.92, slightly below the 0.93 of ACI-CP). The forecast gain is too small to change braking decisions, because the cause of most conflicts is occlusion, not forecasting error. Do not claim an improvement; present it as a negative/neutral result or improve the model (sequence models, map features, intent classification) and re-test.


## Scenario suite, signalling and behaviour model (new)
`python confpark.py --ml --suite-only --suite-episodes 50 --out results` runs six realistic self-parking scenarios (baseline, rainy night with noisier/shorter/dropout-prone sensing, rush hour with 2 extra pedestrians and child runners, tight slots, far slot, near slot). Training and calibration use clear-weather baseline data only, so every other scenario is a genuine distribution shift. Output: `results/scenarios.json`, `results/fig_scenarios.png`.

| Collision % (n=50 per cell) | No ADAS | Fixed margin | Static CP | ACI-CP | Learned+ACI | ConfPark shield |
|---|---|---|---|---|---|---|
| baseline | 26 | 2 | 2 | 6 | 4 | 0 |
| rainy night | 26 | 2 | 4 | 4 | 2 | 0 |
| rush hour | 68 | 6 | 14 | 30 | 12 | 2 |
| tight slot | 22 | 2 | 2 | 6 | 6 | 0 |
| far slot | 22 | 2 | 2 | 2 | 0 | 0 |
| near slot | 44 | 0 | 2 | 2 | 2 | 0 |

The shield is safest but parks in 35-52 s versus 15-22 s with no ADAS. In rush hour the learned behaviour-aware normalisation cuts adaptive-conformal collisions from 30% to 12% (wide error bars at n=50).

**Signalling (`confpark.py`):** turn indicators latch from a 12 m path look-ahead that spans reverse cusps and self-cancel; hazard lights engage on emergency braking, waiting for a pedestrian, or shield creep; brake and reverse lamps follow motion. Metrics: turn-signal compliance (about 100%) and lead time before steering (2-4 s). Visible in the 3D viewer.

**New model:** a behaviour-change classifier (will the pedestrian stop/turn/change speed within 1.5 s), with its own shadow-feature selection, scales the conformal difficulty by (1 + P). Held-out AUC 0.64 vs 0.62 with all features; Brier 0.272 vs 0.275 for the prior alone (a very small gain). A validation gate switches the classifier off whenever its held-out Brier does not beat the prior (`gated_on` in `ml_report.json`); an earlier run with only 1 kept feature failed this gate. See `PATENT_AND_PUBLICATION_GUIDE.md` for limitations and the patent/publication path.
