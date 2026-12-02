# ConfPark: Presentation Guide (about 8 minutes + viva)

## Before you present
1. Open the live page (or `confpark_3d.html` locally, in Chrome or Edge). Click the grey dashed fields in the blue header and type your team, guide and college. They are remembered on that browser.
2. Press **F** for fullscreen, **P** to start the guided tour. Keys: arrows = next/previous step, Space = pause, 1-4 = camera.
3. Have a backup: `results/demo.gif` and the figures in `results/`, in case there is no internet (the page loads Three.js from a CDN).

## Talk script
| Time | What to show | What to say |
|---|---|---|
| 0:00 | Header | Automated parking is safety-critical. Pedestrians appear from behind parked cars, and fixed safety margins are either unsafe or too slow. |
| 1:00 | Tour step 1-2 | Without ADAS the car follows its plan and hits the pedestrian. Our system tracks each pedestrian and builds a conformal risk disc, a region that contains the future position with calibrated probability. |
| 2:30 | Step 3 | Deterministic emergency braking acts too late. Conformal margins act earlier, controlled by one parameter, alpha. |
| 3:30 | Step 4 | Occlusion shield: red strips are gaps we cannot see into. We assume a hidden pedestrian may step out and cap speed so the car can always stop. |
| 4:30 | Architecture card | Hybrid A* planning, Kalman tracking, feature-selected gradient-boosted correction, adaptive conformal inference (ACI), shield plus braking. |
| 5:30 | Chart + cards | Results and trade-off curve. Be honest: a large fixed margin is also very safe; our contribution is a calibrated, controllable trade-off with coverage tracking under shift. |
| 7:00 | Limitations | 2-D kinematic simulator; pedestrian yielding assumption; next step is CARLA or real data. |

## Likely viva questions (honest answers)
* **What is conformal prediction?** A distribution-free way to turn prediction errors on calibration data into a region with a guaranteed coverage level (approximately, for correlated data).
* **Why adaptive (ACI)?** Pedestrian behaviour shifts; ACI adjusts alpha online from observed misses so coverage stays near target.
* **Did the learned model help?** It improved short-horizon forecast error by 7-11% and the selector rejected the injected noise features, but closed-loop safety did not improve over plain ACI. Occlusion, not forecasting, dominates the risk.
* **Is it better than a fixed margin?** Not strictly: a 0.8 m fixed margin reached 0-2% collisions here. Our advantage is a tunable, coverage-calibrated knob (see the alpha-sweep chart).
* **Is this published?** Components exist separately; I found no work combining all of them in parking, but I cannot guarantee it (state the databases you searched).
* **Why simulation?** Safety testing with real pedestrians is unsafe; next step is CARLA and logged data.
