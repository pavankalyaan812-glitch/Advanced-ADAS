#!/usr/bin/env python3
"""Sample working: same pedestrian scenario, No-ADAS vs ConfPark (ACI-CP + occlusion shield). Writes results/demo.gif"""
import os, math, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, Circle
from matplotlib.animation import FuncAnimation, PillowWriter
import confpark as c

ctx = c.Context()
cf = c.Conformal(c.calibrate(ctx, 120))
seed = None
for sd in range(1000, 1100):
    a = c.run_episode(ctx, "none", sd, True, cf, rec=True)
    b = c.run_episode(ctx, "aci_occ", sd, True, cf, rec=True)
    if a["collision"] and b["success"] and not b["collision"]:
        seed = sd; break
print(f"seed {seed}: No-ADAS collision={a['collision']} t={a['time']:.1f}s | ConfPark success={b['success']} t={b['time']:.1f}s, brake events={b['brake_events']}")
print("ConfPark final pose error: %.2f m, %.1f deg" % (b["pos_err"], math.degrees(b["head_err"])))

def body(x, y, th):
    cx, cy = x + c.CEN * math.cos(th), y + c.CEN * math.sin(th)
    hl, hw = c.EGO_L / 2, c.EGO_W / 2
    loc = np.array([[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]])
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    return loc @ R.T + [cx, cy]

fig, axs = plt.subplots(2, 1, figsize=(10, 8))
runs = [("No ADAS", a), ("ConfPark (ACI-CP + occlusion shield)", b)]
step = 3
N = max(len(a["rec"]["ego"]), len(b["rec"]["ego"]))
def draw(f):
    k = f * step
    for ax, (name, r) in zip(axs, runs):
        ax.clear()
        for R in ctx.lot.cars: ax.add_patch(Rectangle((R[0], R[2]), R[1]-R[0], R[3]-R[2], fc="#cfcfcf", ec="k", lw=.4))
        R = ctx.lot.obstacle[0]; ax.add_patch(Rectangle((R[0], R[2]), R[1]-R[0], R[3]-R[2], fc="#d95f02"))
        g = ctx.lot.goal; ax.add_patch(Polygon(body(*g), fc="none", ec="g", ls=":"))
        i = min(k, len(r["rec"]["ego"]) - 1)
        E = np.array(r["rec"]["ego"][: i + 1]); ax.plot(E[:, 0], E[:, 1], c="#0b5fa5", lw=1)
        x, y, th = r["rec"]["ego"][i]
        capv = r["rec"]["cap"][i]
        end = i == len(r["rec"]["ego"]) - 1
        col = "red" if (end and r["collision"]) else ("#e6ab02" if capv < 1.0 else "#0b5fa5")
        ax.add_patch(Polygon(body(x, y, th), fc=col, ec="k", alpha=.8))
        for pid, p in r["rec"]["peds"][i].items():
            ax.add_patch(Circle(p, c.R_PED, fc="#e7298a", ec="k"))
        status = "COLLISION" if (end and r["collision"]) else ("PARKED" if end and r["success"] else ("SLOWING / BRAKING" if capv < 1.0 else "driving"))
        ax.set_title(f"{name}   t={i*c.DT:4.1f}s   {status}", fontsize=10)
        ax.set_xlim(0, 32); ax.set_ylim(-5.5, 11.5); ax.set_aspect("equal"); ax.axis("off")
ani = FuncAnimation(fig, draw, frames=N // step + 8, interval=100)
_out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"); os.makedirs(_out, exist_ok=True)
ani.save(os.path.join(_out, "demo.gif"), writer=PillowWriter(fps=10), dpi=70)
print("saved results/demo.gif")
