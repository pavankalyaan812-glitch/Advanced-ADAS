# Patent and IEEE publication guide for ConfPark (read this first)

*I am not a lawyer. This is orientation and a draft for your patent attorney or college IPR cell, not legal advice.*

## 1. Two different things
* **IEEE publishes papers; it does not grant patents.** Patents are granted by a national or regional patent office (for example the Indian Patent Office, USPTO or EPO). You can do both, but in this order: **file the patent first, then publish.**
* A patent needs **novelty** (nothing public before your filing), **inventive step** and **industrial applicability**. Software-only ideas are often rejected (India s.3(k), EPO "technical effect" rules), so claims must be written as a vehicle control system with sensors and actuators, not as a mathematical method.

## 2. Do not disclose publicly before filing
Public disclosure can destroy novelty in many countries (grace periods vary and are narrow).
* Keep the GitHub repository **private** and do not share the 3D demo link publicly.
* A presentation to a college audience may count as disclosure. Ask your IPR cell, and consider a **provisional application** (cheap, gives a priority date, usually 12 months to file the complete one) before presenting.
* arXiv preprints and conference submissions are disclosures too. Submit after filing.

## 3. What the prior-art search found (not a formal search)
| Idea | Status |
|---|---|
| Turn signals / hazard lights during parking, signalling intent to pedestrians | **Already heavily patented and studied** (e.g. US 8710975 on indicating leaving a parking space; US 9868389 / 9694736 / 9878659 vehicle state indication; US 12195045 ground-projection intent display; external-HMI research). **Not patentable on its own.** |
| Conformal prediction in vehicles | Existing work and patents (e.g. conformal ultrasonic classification, US 12466413) |
| Barrier-function / probabilistic shields for parking with pedestrians | Published research |
| **Combination**: adaptive conformal pedestrian regions + behaviour-aware difficulty normalisation + occlusion "phantom-pedestrian" corridors + speed cap + hazard signalling tied to the calibrated risk state, with an online coverage monitor | I found no document combining all of these. **A professional search must confirm this.** |

So the only plausible inventive angle is the **combination and its coupling to vehicle actuation**, not the lamps.

## 4. Honest weaknesses (examiners and reviewers will see these)
* A tuned fixed 0.8 m margin was nearly as safe in most scenarios; the conformal advantage is a *calibrated, tunable* trade-off, strongest under distribution shift (rush hour: adaptive conformal 30% vs learned-normalised 12% collisions, n=50 per cell, wide error bars).
* The behaviour classifier is weak (held-out AUC 0.64) and accepted one decoy feature (`ego_heading`), probably a simulator timing artefact.
* Everything is simulated (2-D kinematic model, my pedestrian model). Strong claims need CARLA or real logged data.

## 5. Draft invention disclosure (for your attorney to rewrite)
**Title:** Vehicle parking control system using calibrated adaptive pedestrian-risk regions and occlusion-aware speed limiting with risk-coupled signalling.

**Technical field:** Advanced driver-assistance and automated parking of road vehicles.

**Problem:** Pedestrians emerging from between parked vehicles are detected late; fixed safety margins are either unsafe or needlessly slow, and sensor degradation or erratic behaviour breaks their assumptions.

**Summary:** A controller (a) tracks pedestrians from vehicle sensors, (b) forecasts their positions at several horizons, (c) computes for each horizon a risk radius equal to a calibrated quantile of normalised forecast errors, scaled by a learned difficulty estimate that includes a predicted probability of imminent behaviour change, (d) adapts the quantile level online from observed misses, (e) identifies gaps between parked vehicles that are not observable and treats each as a potential pedestrian emergence corridor, (f) limits vehicle speed so the vehicle can stop before predicted conflicts with the risk regions or with the corridors, and (g) controls exterior lamps (hazard on emergency braking, waiting or creeping past an occluded gap; turn indicators from a path look-ahead that spans direction changes).

**Candidate claims (draft):**
1. A parking control method comprising steps (a)-(f) above, executed on a processor connected to vehicle sensors and a brake/drive actuator.
2. The method of claim 1 wherein the difficulty estimate is produced by a model trained on logged drives, with input features chosen by comparing each feature's held-out importance against shuffled shadow copies over repeated drive-level resamples.
3. The method of claim 1 wherein the quantile level is updated by a step proportional to the difference between a target miss rate and the observed miss indicator.
4. The method of claim 1 wherein the speed limit for a corridor is the speed from which the vehicle can stop within the available path length given latency and an assumed emergence-and-detection time.
5. The method of claim 1 wherein the hazard lamps are activated when the speed limit is below a threshold fraction of the commanded speed.
6. A system and a non-transitory medium implementing claim 1.

**Figures to attach:** `fig_scenario.png`, architecture diagram (in the 3D page), `fig_coverage.png`, `fig_ml_selection.png`, `fig_scenarios.png`.

## 6. Realistic path to an IEEE paper
1. Formal prior-art search, then file a provisional patent.
2. Add validation outside your own simulator (CARLA, or a public pedestrian dataset for the forecasting part) and stronger baselines (MPC with fixed margins, learned planners).
3. Report confidence intervals, sensitivity to the pedestrian-yielding assumption, and the negative results above.
4. Target venues: IEEE Intelligent Vehicles Symposium, IEEE ITSC, IEEE Access, IEEE Transactions on Intelligent Vehicles. Check each venue's current deadline and page limits.
5. Cite the prior art in section 3 and use the cloud pipeline (`CLOUD.md`) for reproducibility, publishing the code only after the patent filing.
