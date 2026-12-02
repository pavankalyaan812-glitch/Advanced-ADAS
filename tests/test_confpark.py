import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import confpark as c
import learn

CTX = c.Context()


def test_planner_is_collision_free_and_reverse_in():
    assert any(s["dir"] < 0 for s in CTX.segs)                       # contains a reverse segment
    for s in CTX.segs:
        assert c.poses_free(s["pts"][::5], CTX.lot.R_all, 0.05)


def test_nominal_parking_succeeds():
    r = c.run_episode(CTX, "none", 0, False, ped_free=True)
    assert r["success"] and not r["static_collision"] and r["pos_err"] < 0.4


def test_episode_is_deterministic():
    a = c.run_episode(CTX, "aeb", 1003, False)
    b = c.run_episode(CTX, "aeb", 1003, False)
    assert (a["collision"], a["time"], a["min_clear"]) == (b["collision"], b["time"], b["min_clear"])


def test_adas_reduces_collisions_vs_no_adas():
    cf = c.Conformal(c.calibrate(CTX, 40))
    n = 40
    base = sum(c.run_episode(CTX, "none", 1000 + i, False)["collision"] for i in range(n))
    prot = sum(c.run_episode(CTX, "cp", 1000 + i, False, cf)["collision"] for i in range(n))
    assert prot < base


def test_conformal_radius_monotone_in_alpha():
    pools = [list(np.random.default_rng(0).gamma(2, 0.3, 500)) for _ in c.HOR]
    r = [c.Conformal(pools, alpha=a).radius(2) for a in (0.2, 0.1, 0.05, 0.01)]
    assert r == sorted(r)


def test_aci_widens_after_misses():
    cf = c.Conformal([list(np.linspace(0.1, 1, 200))] * len(c.HOR), alpha=0.1, gamma=0.05)
    r0 = cf.radius(0)
    for _ in range(30):
        cf.observe(0, 5.0, cf.radius(0))                              # persistent misses
    assert cf.radius(0) > r0


def test_gbm_fits_nonlinear_signal():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(1500, 3))
    y = np.sin(X[:, 0]) + 0.5 * (X[:, 1] > 0)
    m = learn.GBM(n_trees=60, seed=0).fit(X, y)
    assert np.mean((m.predict(X) - y) ** 2) < 0.5 * np.var(y)


def test_shadow_selection_rejects_noise():
    rng = np.random.default_rng(2)
    n = 2400
    g = np.repeat(np.arange(60), n // 60)
    X = rng.normal(size=(n, 4))
    y = 2 * np.abs(X[:, 0]) + 1.0 * X[:, 1] ** 2 + 0.3 * rng.normal(size=n)
    sel, freq, _, _ = learn.shadow_stability_selection(X, y, g, list("abcd"), B=6, thr=0.7)
    assert 0 in sel and 1 in sel and 2 not in sel and 3 not in sel


def test_all_scenarios_plan_and_park():
    for name in c.SCENARIOS:
        cx = c.Context(name)
        r = c.run_episode(cx, "none", 0, False, ped_free=True)
        assert r["success"], name


def test_turn_signals_precede_steering_and_comply():
    r = c.run_episode(CTX, "none", 0, False, ped_free=True)
    assert r["sig_comp"] > 0.9                      # correct-side indicator while steering
    assert r["sig_lead"] is None or r["sig_lead"] >= 1.0   # indicator leads steering onset


def test_hazard_lights_engage_under_shield():
    cf = c.Conformal(c.calibrate(CTX, 30))
    r = c.run_episode(CTX, "aci_occ", 1004, True, cf)
    assert np.mean((np.array(r["lamp_hist"]) & 4) > 0) > 0.05      # hazard active while creeping past occluded gaps
    r0 = c.run_episode(CTX, "none", 1004, True, cf)
    assert np.mean((np.array(r0["lamp_hist"]) & 4) > 0) == 0.0      # never without a supervisor


def test_rainy_night_degrades_sensing():
    rn = c.Context("rainy_night")
    assert rn.scn["sigma"] > c.SIGMA_Z and rn.scn["range"] < c.SENS_RANGE


def test_auc_metric():
    y = np.array([0, 0, 1, 1]); assert learn.auc_score(y, np.array([.1, .2, .8, .9])) == 1.0
    assert learn.auc_score(y, np.array([.5, .5, .5, .5])) == 0.5


def test_selector_rejects_noise_and_negligible_features():
    import numpy as np
    from learn import shadow_stability_selection
    rng = np.random.default_rng(0)
    n = 3000
    X = np.column_stack([rng.normal(size=n), rng.normal(size=n), rng.normal(size=n)])   # strong, negligible, noise
    y = 2.0 * X[:, 0] + 0.001 * X[:, 1] + 0.1 * rng.normal(size=n)
    g = np.repeat(np.arange(30), n // 30)
    sel, freq, _, cut = shadow_stability_selection(X, y, g, ["strong", "negligible", "noise"], B=6)
    assert sel == [0] and cut > 0
