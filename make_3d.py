#!/usr/bin/env python3
"""Exports real simulations (3 scenarios x 6 methods, identical pedestrians) into a self-contained interactive 3-D viewer."""
import json, math, os, sys, numpy as np
import confpark as c

BASE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get("CONFPARK_RESULTS", os.path.join(BASE, "results"))      # folder written by confpark.py --out
if not os.path.exists(os.path.join(RES, "summary.json")):
    sys.exit("results/summary.json not found: run  python confpark.py --episodes 20 --cal 40 --out results  first (or set CONFPARK_RESULTS)")

ctx = c.Context(); pools = c.calibrate(ctx, 120); cf = c.Conformal(pools); lot = ctx.lot
METHODS = ["none", "aeb", "fixed", "cp", "aci", "aci_occ"]

def export(r, method):
    fr, E, STEP = [], r["rec"]["ego"], 2
    for k in range(0, len(E), STEP):
        x, y, th = E[k]; k2 = min(k + 1, len(E) - 1); k0 = max(k - 1, 0)
        dx, dy = E[k2][0] - E[k0][0], E[k2][1] - E[k0][1]
        ds = math.hypot(dx, dy); v = ds / (c.DT * (k2 - k0 or 1))
        rev = int(dx * math.cos(th) + dy * math.sin(th) < -1e-4)
        dth = c.wrap(E[k2][2] - E[k0][2]) * (-1 if rev else 1)
        steer = float(np.clip(math.atan(c.WB * dth / ds), -c.MAX_STEER, c.MAX_STEER)) if ds > 1e-3 else 0.0
        ec = np.array([x + c.CEN * math.cos(th), y + c.CEN * math.sin(th)])
        occ = [i for i, (gx, sd) in enumerate(lot.gaps) if abs(gx - x) < 9 and
               c.seg_blocked(ec, np.array([gx, 6.9 if sd > 0 else -0.9]), lot.R_los)]
        fr.append([round(x, 2), round(y, 2), round(th, 3), round(min(r["rec"]["cap"][k], 3.0), 2), round(v, 2),
                   [[i, round(float(p[0]), 2), round(float(p[1]), 2)] for i, p in r["rec"]["peds"][k].items()],
                   [[round(t[0], 2), round(t[1], 2), round(t[2], 2)] for t in r["rec"]["trk"][k]], occ, round(steer, 3), rev, int(r["rec"]["lamp"][k])])
    return dict(m=method, f=fr, collision=bool(r["collision"]), success=bool(r["success"]), time=round(r["time"], 1),
                clear=round(float(r["min_clear"]), 2) if r["min_clear"] < 90 else None, brakes=int(r["brake_events"]))

scen = []
for name, want in (("baseline", 3), ("rainy_night", 1), ("rush_hour", 1)):          # realistic scenarios share the same lot geometry
    cx = ctx if name == "baseline" else c.Context(name)
    got, sd = 0, 1000
    while got < want and sd < 1400:
        a = c.run_episode(cx, "none", sd, True, cf, rec=True)
        b = c.run_episode(cx, "aci_occ", sd, True, cf, rec=True)
        if a["collision"] and b["success"] and not b["collision"]:
            runs = {m: export(a if m == "none" else b if m == "aci_occ" else c.run_episode(cx, m, sd, True, cf, rec=True), m) for m in METHODS}
            scen.append(dict(seed=sd, name=name, runs=runs)); got += 1
        sd += 1
S = json.load(open(os.path.join(RES, "summary.json")))
rows = [[c.LABEL[m], round(100 * S[f"shift|{m}"]["collision_rate"], 1), S[f"shift|{m}"]["mean_time_success"], S[f"shift|{m}"]["coverage"]] for m in METHODS]
data = dict(cars=lot.cars.tolist(), obst=lot.obstacle[0].tolist(), gaps=lot.gaps.tolist(), goal=lot.goal.tolist(),
            path=[[round(float(p[0]), 2), round(float(p[1]), 2)] for sg in ctx.segs for p in sg["pts"][::5]],
            scen=scen, methods=METHODS, labels={m: c.LABEL[m] for m in METHODS}, rows=rows, dt=c.DT * 2, cen=c.CEN, wb=c.WB,
            ego=[c.EGO_L, c.EGO_W], lot=dict(x0=lot.slot_x[0], pitch=lot.pitch, n=lot.n))
sweep = {"cp": [], "aci": []}
try:
    sweep = json.load(open(os.path.join(RES, "pareto.json"))); sweep.pop("n", None)       # produced by: confpark.py --pareto
except OSError:
  for al in (0.2, 0.1, 0.05, 0.02, 0.01):                          # alpha sweep -> safety/efficiency Pareto curve
      cfa = c.Conformal(pools, alpha=al)
      for m in sweep:
          R = [c.run_episode(ctx, m, 1000 + i, True, cfa) for i in range(60)]
          ok = [r["time"] for r in R if r["success"]]
          sweep[m].append([al, round(100 * float(np.mean([r["collision"] for r in R])), 1), round(float(np.mean(ok)), 1) if ok else None])
data["pareto"] = sweep
try:
    su = json.load(open(os.path.join(RES, "scenarios.json")))
    data["suite"] = {n: {m: [round(100 * d[m]["collision_rate"], 1), d[m]["mean_time"]] for m in ("none", "cp", "aci_occ") if m in d} for n, d in su.items()}
except OSError:
    data["suite"] = None
try:
    rp = json.load(open(os.path.join(RES, "ml_report.json")))
    data["ml"] = dict(n=len(rp["features"]), sel=rp["selected"], mae=[[round(h["mae_cv"], 3), round(h["mae_ml"], 3)] for h in rp["horizons"]])
except OSError:
    data["ml"] = None
html = open(os.path.join(BASE, "viewer_template.html")).read()
CDN = '<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>'
if os.path.exists(os.path.join(BASE, "vendor", "three.min.js")):                         # inline three.js so the viewer works offline
    html = html.replace(CDN, "<script>" + open(os.path.join(BASE, "vendor", "three.min.js")).read() + "</script>")
for key, ph in (("team", "Team member names"), ("guide", "Guide name"), ("college", "College / Department")):
    for a in sys.argv[2:]:                                        # e.g.  python make_3d.py out.html team="A, B" guide="Dr. X" college="CSE, SIST"
        if a.startswith(key + "="):
            html = html.replace(">" + ph + "<", ">" + a.split("=", 1)[1].replace("<", "") + "<")
html = html.replace("__DATA__", json.dumps(data, separators=(",", ":")))
open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(BASE, "confpark_3d.html"), "w").write(html)
print("scenarios", [(s["name"], s["seed"]) for s in scen], "bytes", len(html))
