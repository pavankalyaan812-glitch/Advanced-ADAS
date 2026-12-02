#!/usr/bin/env python3
"""
ConfPark: Adaptive Conformal Risk Envelopes and Occlusion-Aware Speed Shielding
for Automated Parking with ADAS-Grade Emergency Intervention
-----------------------------------------------------------------------------
Pure Python (numpy + matplotlib).  Run:  python confpark.py --help

Pipeline (all implemented here)
  1. Lot model              : two parking rows, aisle, static obstacle, occluding parked cars
  2. Planner                : Hybrid A* (aisle approach) + Hermite analytic expansion
                              + analytic reverse-in (arc + straight) with collision validation
  3. Tracker/controller     : pure-pursuit with cusp handling, speed profile, actuator limits
  4. Perception             : ray-cast line-of-sight occlusion, noisy/dropout detections,
                              0.2 s latency, constant-velocity Kalman tracker
  5. ADAS supervisor        : conformal risk envelopes + AEB-style speed limiting
        none     - no ADAS (planner only)
        aeb      - deterministic TTC-style AEB (point pedestrian)
        fixed    - hand-tuned constant safety margin
        cp       - static split conformal prediction (offline calibration)
        aci      - adaptive conformal inference (online alpha update)  [ours]
        aci_occ  - aci + occlusion-aware phantom-pedestrian speed shield [ours, full]
  6. Monte-Carlo benchmark  : in-distribution and distribution-shifted (erratic) pedestrians
"""
import argparse, bisect, copy, heapq, json, math, os, time
from collections import defaultdict, deque
import numpy as np
from learn import ped_features, train_predictor, FEATS

# ----------------------------------------------------------------------------- parameters
DT = 0.1
WB, EGO_L, EGO_W, REAR_OH = 2.7, 4.5, 1.85, 0.9
CEN = EGO_L / 2 - REAR_OH                 # rear axle -> geometric centre
MAX_STEER = 0.55
V_FWD, V_REV = 2.5, 1.5                   # m/s  (9 km/h / 5.4 km/h)
A_ACC, A_BRK_MAX = 1.0, 6.0               # m/s^2
LAT_STEPS = 2                             # perception + actuation latency (0.2 s)
R_PED, SIGMA_Z, SENS_RANGE = 0.30, 0.08, 14.0
HOR = np.arange(1, 8) * 0.4               # conformal horizons: 0.4 ... 2.8 s
HSTEPS = np.round(HOR / DT).astype(int)
TJ = 0.2 * np.arange(1, 16)               # supervisor look-ahead grid (0.2 ... 3.0 s)
PH = dict(a_b=4.0, t_r=0.7, floor=0.8, length=3.5, r=0.55)   # phantom-shield parameters
A_COMFORT = 3.0                           # supervisor braking profile (m/s^2)
FIXED_MARGIN = 0.8                          # metres, 'fixed' baseline (swept by --pareto)
ALPHA, GAMMA = 0.05, 0.02                 # target miscoverage, ACI step size
START = (1.6, 3.2, 0.0)
SCENARIOS = {   # realistic self-parking scenarios (sensor degradation is unknown to the filter -> distribution shift)
    "baseline":    dict(target=6, pitch=2.6,  sigma=SIGMA_Z, range=SENS_RANGE, dropout=0.05, extra_peds=0, child=0.0),
    "rainy_night": dict(target=6, pitch=2.6,  sigma=0.20,    range=8.0,        dropout=0.25, extra_peds=0, child=0.0),
    "rush_hour":   dict(target=6, pitch=2.6,  sigma=SIGMA_Z, range=SENS_RANGE, dropout=0.05, extra_peds=2, child=0.3),
    "tight_slot":  dict(target=6, pitch=2.45, sigma=SIGMA_Z, range=SENS_RANGE, dropout=0.05, extra_peds=0, child=0.0),
    "far_slot":    dict(target=8, pitch=2.6, wall_x=37.0,  sigma=SIGMA_Z, range=SENS_RANGE, dropout=0.05, extra_peds=0, child=0.0),
    "near_slot":   dict(target=2, pitch=2.6, obst_x=21.0,  sigma=SIGMA_Z, range=SENS_RANGE, dropout=0.05, extra_peds=0, child=0.0),
}


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# ----------------------------------------------------------------------------- geometry
def seg_blocked(p, q, R):
    """Is segment p->q blocked by any axis-aligned rectangle in R (N,4: xmin,xmax,ymin,ymax)?"""
    d = q - p
    d = np.where(np.abs(d) < 1e-12, 1e-12, d)
    t1x, t2x = (R[:, 0] - p[0]) / d[0], (R[:, 1] - p[0]) / d[0]
    t1y, t2y = (R[:, 2] - p[1]) / d[1], (R[:, 3] - p[1]) / d[1]
    tmin = np.maximum(np.minimum(t1x, t2x), np.minimum(t1y, t2y))
    tmax = np.minimum(np.maximum(t1x, t2x), np.maximum(t1y, t2y))
    return bool(np.any((tmax >= np.maximum(tmin, 0.0)) & (tmin <= 1.0)))


def ego_pts(x, y, th, margin=0.0):
    cx, cy = x + CEN * math.cos(th), y + CEN * math.sin(th)
    hl, hw = EGO_L / 2 + margin, EGO_W / 2 + margin
    loc = np.array([[hl, hw], [hl, -hw], [-hl, hw], [-hl, -hw], [hl, 0], [-hl, 0], [0, hw], [0, -hw],
                    [hl / 2, hw], [hl / 2, -hw], [-hl / 2, hw], [-hl / 2, -hw]])
    c, s = math.cos(th), math.sin(th)
    return np.stack([cx + loc[:, 0] * c - loc[:, 1] * s, cy + loc[:, 0] * s + loc[:, 1] * c], 1)


def pts_hit(P, R):
    return bool(np.any((P[:, None, 0] > R[None, :, 0]) & (P[:, None, 0] < R[None, :, 1]) &
                       (P[:, None, 1] > R[None, :, 2]) & (P[:, None, 1] < R[None, :, 3])))


def dist_obb(px, py, cx, cy, th, hl=EGO_L / 2, hw=EGO_W / 2):
    """Distance from point(s) to oriented bounding box (broadcasting)."""
    dx, dy = px - cx, py - cy
    c, s = np.cos(th), np.sin(th)
    lx, ly = dx * c + dy * s, -dx * s + dy * c
    return np.hypot(np.maximum(np.abs(lx) - hl, 0.0), np.maximum(np.abs(ly) - hw, 0.0))


def arc_poses(x, y, th, v, delta, ts):
    """Closed-form constant-(v,delta) bicycle rollout (rear axle). Returns arrays of x,y,theta."""
    k = math.tan(delta) / WB
    if abs(k) < 1e-4:
        return x + v * ts * math.cos(th), y + v * ts * math.sin(th), th + 0 * ts
    tht = th + v * k * ts
    return x + (np.sin(tht) - math.sin(th)) / k, y - (np.cos(tht) - math.cos(th)) / k, tht


# ----------------------------------------------------------------------------- parking lot
class Lot:
    def __init__(self, target=6, pitch=2.6, n=10, x0=4.0, wall_x=31.5, obst_x=9.5):
        self.target, self.pitch, self.n = target, pitch, n
        self.slot_x = [x0 + pitch * i for i in range(n)]
        cars = []
        for i, x in enumerate(self.slot_x):
            if i != target:
                cars.append((x - 0.95, x + 0.95, 6.0, 11.0))     # top row
            cars.append((x - 0.95, x + 0.95, -5.0, 0.0))         # bottom row
        self.cars = np.array(cars)
        self.obstacle = np.array([[obst_x, obst_x + 1.2, 1.4, 2.7]])         # pallet/cart in aisle
        self.walls = np.array([[-5, 0.3, -6, 14], [wall_x, wall_x + 4.5, -6, 14], [-5, 36, 11.2, 15], [-5, 3.0, -6, 0.0]])
        self.R_los = np.vstack([self.cars, self.obstacle])        # occluders for sensing
        self.R_all = np.vstack([self.cars, self.obstacle, self.walls])
        gaps = []                                                 # pedestrian emergence points
        for i in range(n - 1):
            gx = x0 + pitch * (i + 0.5)
            if i != target and i + 1 != target:
                gaps.append((gx, +1))
            gaps.append((gx, -1))
        self.gaps = np.array(gaps)
        self.goal = np.array([self.slot_x[target], 9.55, -np.pi / 2])


# ----------------------------------------------------------------------------- planner
def hermite(p0, p1, n=40):
    d = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    t0 = d * np.array([math.cos(p0[2]), math.sin(p0[2])])
    t1 = d * np.array([math.cos(p1[2]), math.sin(p1[2])])
    s = np.linspace(0, 1, n)[:, None]
    h00, h10, h01, h11 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s, -2 * s**3 + 3 * s**2, s**3 - s**2
    P = h00 * np.array(p0[:2]) + h10 * t0 + h01 * np.array(p1[:2]) + h11 * t1
    dP = np.gradient(P, axis=0)
    th = np.arctan2(dP[:, 1], dP[:, 0])
    th[0], th[-1] = p0[2], p1[2]
    return np.column_stack([P, th])


def max_curvature(poses):
    ds = np.hypot(*np.diff(poses[:, :2], axis=0).T)
    dth = np.abs(wrap(np.diff(poses[:, 2])))
    return float(np.max(dth / np.maximum(ds, 1e-6)))


def poses_free(poses, R, margin):
    return not any(pts_hit(ego_pts(p[0], p[1], p[2], margin), R) for p in poses)


def reverse_in(lot, R, s_str):
    """Analytic reverse-in: arc (radius R) tangent to a straight reverse along the slot axis."""
    gx, gy, _ = lot.goal
    y1 = gy - s_str
    C = np.array([gx + R, y1])
    psi = np.linspace(-np.pi / 2, -np.pi, int(R * np.pi / 2 / 0.1))
    arc = np.column_stack([C[0] + R * np.cos(psi), C[1] + R * np.sin(psi), psi + np.pi / 2])
    ys = np.arange(y1, gy + 1e-9, 0.1)
    stra = np.column_stack([np.full_like(ys, gx), ys, np.full_like(ys, -np.pi / 2)])
    return np.vstack([arc, stra[1:]]), (gx + R, y1 - R, 0.0)


def hybrid_astar(lot, start, goal, max_iter=25000):
    R = lot.R_all
    steers, STEP, NS = (-0.55, -0.28, 0.0, 0.28, 0.55), 0.8, 4
    key = lambda s: (round(s[0] / 0.4), round(s[1] / 0.4), round(wrap(s[2]) / (np.pi / 12)) % 24)
    hfun = lambda s: math.hypot(goal[0] - s[0], goal[1] - s[1]) + 1.0 * abs(wrap(goal[2] - s[2]))
    nodes = [dict(s=start, par=-1, d=1, tr=[start], g=0.0, st=0.0)]
    heap, best, it = [(hfun(start), 0)], {key(start): 0.0}, 0
    while heap and it < max_iter:
        _, i = heapq.heappop(heap)
        nd = nodes[i]
        it += 1
        s = nd["s"]
        if math.hypot(goal[0] - s[0], goal[1] - s[1]) < 20 and it % 2 == 0:
            H = hermite(s, goal)
            fwd = (goal[0] - s[0]) * math.cos(s[2]) + (goal[1] - s[1]) * math.sin(s[2]) > 0
            if fwd and max_curvature(H) < 0.21 and poses_free(H[::2], R, 0.25):
                chain, j = [], i
                while j >= 0:
                    chain.append(j)
                    j = nodes[j]["par"]
                P, D = [], []
                for j in reversed(chain):
                    for q in nodes[j]["tr"]:
                        P.append(q)
                        D.append(nodes[j]["d"])
                for q in H:
                    P.append(tuple(q))
                    D.append(1)
                return np.array(P), np.array(D), it
        for d in (1, -1):
            for st in steers:
                x, y, th = s
                ok, tr = True, []
                for _ in range(NS):
                    ds = STEP / NS
                    x += d * ds * math.cos(th)
                    y += d * ds * math.sin(th)
                    th = wrap(th + d * ds * math.tan(st) / WB)
                    if pts_hit(ego_pts(x, y, th, 0.25), R):
                        ok = False
                        break
                    tr.append((x, y, th))
                if not ok:
                    continue
                g = nd["g"] + STEP * (1 + 0.5 * (d < 0)) + 0.15 * abs(st) + 0.2 * abs(st - nd["st"]) + (4.0 if d != nd["d"] and i > 0 else 0)
                ns = (x, y, th)
                k = key(ns)
                if g < best.get(k, 1e18):
                    best[k] = g
                    nodes.append(dict(s=ns, par=i, d=d, tr=tr, g=g, st=st))
                    heapq.heappush(heap, (g + 1.5 * hfun(ns), len(nodes) - 1))
    raise RuntimeError("Hybrid A* failed")


def resample_segments(P, D, ds=0.1):
    """Split by direction, resample to uniform arc-length spacing."""
    segs, a = [], 0
    for b in range(1, len(P) + 1):
        if b == len(P) or D[b] != D[a]:
            q = np.array(P[a:b])
            if len(q) >= 2:
                s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(q[:, :2], axis=0).T))])
                if s[-1] > 0.2:
                    sn = np.arange(0, s[-1], ds)
                    th = np.interp(sn, s, np.unwrap(q[:, 2]))
                    segs.append(dict(pts=np.column_stack([np.interp(sn, s, q[:, 0]), np.interp(sn, s, q[:, 1]), th]), dir=int(D[a])))
            a = b
    return segs


def plan(lot):
    for Rr in (4.7, 5.0, 5.4):
        for s_str in (3.0, 2.6, 3.4):
            rev, A = reverse_in(lot, Rr, s_str)
            if poses_free(rev[::2], lot.R_all, 0.10):
                P, D, it = hybrid_astar(lot, START, A)
                P = list(map(tuple, P)) + list(map(tuple, rev))
                D = list(D) + [-1] * len(rev)
                return resample_segments(P, np.array(D)), dict(R=Rr, s_str=s_str, astar_iters=it)
    raise RuntimeError("no feasible reverse-in primitive")


# ----------------------------------------------------------------------------- tracker/controller
class PathTracker:
    def __init__(self, segs):
        self.segs, self.k, self.i, self.done = segs, 0, 0, False

    def step(self, x, y, th, v):
        if self.done:
            return 0.0, 0.0
        sg = self.segs[self.k]
        P, d = sg["pts"], sg["dir"]
        w = P[self.i:self.i + 40, :2]
        self.i += int(np.argmin(np.hypot(w[:, 0] - x, w[:, 1] - y)))
        rem = (len(P) - 1 - self.i) * 0.1
        Ld = 0.9 + 0.7 * abs(v)
        jt = min(len(P) - 1, self.i + int(Ld / 0.1))
        tx, ty = P[jt, :2]
        heading = th if d > 0 else th + math.pi
        alpha = wrap(math.atan2(ty - y, tx - x) - heading)
        kappa = 2 * math.sin(alpha) / max(math.hypot(tx - x, ty - y), 0.5)
        delta = float(np.clip(d * math.atan(WB * kappa), -MAX_STEER, MAX_STEER))
        vmax = V_FWD if d > 0 else V_REV
        if rem < 0.12:
            if abs(v) < 0.05:
                self.k += 1
                self.i = 0
                if self.k >= len(self.segs):
                    self.done = True
            return 0.0, delta
        vref = min(vmax, math.sqrt(2 * 1.0 * rem) + 0.15)
        return d * vref, delta


    def preview(self, dist=12.0):
        """Signed heading change (rad, +left in the vehicle frame) over the next `dist` metres of path, looking across
        cusps into the next segment (turn-signal look-ahead)."""
        tot, budget, k, i = 0.0, dist, self.k, self.i
        while budget > 0.05 and k < len(self.segs) and not self.done:
            P, d = self.segs[k]["pts"], self.segs[k]["dir"]
            j1 = min(len(P) - 1, i + int(budget / 0.1))
            tot += d * wrap(P[j1, 2] - P[i, 2])
            budget -= max((j1 - i) * 0.1, 0.1)
            k, i = k + 1, 0
        return tot


# ----------------------------------------------------------------------------- perception
F_KF = np.array([[1, 0, DT, 0], [0, 1, 0, DT], [0, 0, 1, 0], [0, 0, 0, 1.0]])
_q = 0.6**2
Q_KF = _q * np.array([[DT**4 / 4, 0, DT**3 / 2, 0], [0, DT**4 / 4, 0, DT**3 / 2],
                      [DT**3 / 2, 0, DT**2, 0], [0, DT**3 / 2, 0, DT**2]])
H_KF = np.array([[1, 0, 0, 0], [0, 1, 0, 0.0]])
R_KF = np.eye(2) * SIGMA_Z**2


class KF:
    def __init__(self, z):
        self.x = np.array([z[0], z[1], 0.0, 0.0])
        self.P = np.diag([SIGMA_Z**2, SIGMA_Z**2, 1.5**2, 1.5**2])
        self.n_upd, self.since = 1, 0
        self.vh = deque(maxlen=6)                 # recent velocity estimates (feature source)

    def predict(self):
        self.x = F_KF @ self.x
        self.P = F_KF @ self.P @ F_KF.T + Q_KF
        self.since += 1

    def update(self, z):
        S = H_KF @ self.P @ H_KF.T + R_KF
        K = self.P @ H_KF.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - H_KF @ self.x)
        self.P = (np.eye(4) - K @ H_KF) @ self.P
        self.n_upd += 1
        self.since = 0


def ped_visible(ego_c, p, R_los, rng_max=SENS_RANGE):
    if math.hypot(p[0] - ego_c[0], p[1] - ego_c[1]) > rng_max:
        return False
    for off in ((0, 0), (0.25, 0), (-0.25, 0), (0, 0.25), (0, -0.25)):
        if not seg_blocked(ego_c, p + np.array(off), R_los):
            return True
    return False


# ----------------------------------------------------------------------------- pedestrians
class Ped:
    def __init__(self, rng, gx, side, speed, shifted):
        self.gx, self.side, self.speed = gx, side, speed
        self.p = np.array([gx + rng.uniform(-0.1, 0.1), 7.8 if side > 0 else -2.0])
        self.v = np.array([0.0, -side * 0.5 * speed])
        self.ang = -side * math.pi / 2
        self.sig, self.lam = (0.5, 0.5) if shifted else (0.15, 0.1)
        self.stop_t, self.left, self.age, self.alive = 0.0, False, 0.0, True
        self.ev, self.n0 = [], 0                  # behaviour-change event times (labels for the intent classifier)

    def step(self, rng, d_ego=99.0, v_ego=0.0):
        in_row = (self.p[1] > 6.0) if self.side > 0 else (self.p[1] < 0.0)
        if not in_row:
            self.left = True
            if rng.random() < self.lam * DT:
                e = rng.integers(3)
                self.ev.append(self.age)
                if e == 0:
                    self.stop_t = rng.uniform(0.5, 1.5)
                elif e == 1:
                    self.ang += rng.uniform(-1.2, 1.2)
                else:
                    self.speed = float(np.clip(self.speed * rng.uniform(0.5, 1.6), 0.4, 2.4))
        yielding = d_ego < 1.5 and abs(v_ego) < 1.0          # pedestrians yield to a stopped / creeping car (<3.6 km/h)
        des = np.zeros(2) if (self.stop_t > 0 or yielding) else self.speed * np.array([math.cos(self.ang), math.sin(self.ang)])
        self.stop_t -= DT
        self.v += 3.0 * (des - self.v) * DT + self.sig * math.sqrt(DT) * rng.normal(size=2)
        if in_row and not self.left:
            self.v[0] = 0.0
        self.p = self.p + self.v * DT
        if not self.left:
            self.p[0] = float(np.clip(self.p[0], self.gx - 0.2, self.gx + 0.2))
        else:
            self.p[0] = float(np.clip(self.p[0], 0.8, 31.0))
            if self.side > 0 and self.p[1] > 5.95:
                self.p[1], self.v[1] = 5.95, min(self.v[1], 0.0)
            if self.side < 0 and self.p[1] < 0.05:
                self.p[1], self.v[1] = 0.05, max(self.v[1], 0.0)
        self.age += DT
        crossed = (self.side > 0 and self.p[1] < 0.3) or (self.side < 0 and self.p[1] > 5.7)
        if crossed or self.age > 25:
            self.alive = False


# ----------------------------------------------------------------------------- conformal calibrator
class Conformal:
    """Per-horizon (adaptive) split-conformal radius estimator.
       adaptive=False -> static split CP;  adaptive=True -> Adaptive Conformal Inference (Gibbs & Candes)
       with online score augmentation of the calibration pool."""

    def __init__(self, pools, alpha=ALPHA, adaptive=True, gamma=GAMMA):
        self.pool = [sorted(p) for p in pools]
        self.alpha, self.adaptive, self.gamma = alpha, adaptive, gamma
        self.a = [alpha] * len(pools)
        self.cache = [None] * len(pools)

    def radius(self, hi):
        if self.cache[hi] is None:
            P = self.pool[hi]
            n = len(P)
            lvl = 1 - self.a[hi]
            k = min(n - 1, max(0, int(math.ceil((n + 1) * lvl)) - 1))
            self.cache[hi] = P[k]
        return self.cache[hi]

    def observe(self, hi, score, q_used):
        if self.adaptive:
            miss = float(score > q_used)
            self.a[hi] = float(np.clip(self.a[hi] + self.gamma * (self.alpha - miss), 0.003, 0.6))
            bisect.insort(self.pool[hi], score)
            self.cache[hi] = None


def q_profile(cf):
    return np.interp(TJ, np.concatenate([[0.0], HOR]), np.concatenate([[0.15], [cf.radius(h) for h in range(len(HOR))]]))


# ----------------------------------------------------------------------------- ADAS supervisor
def track_conflict_cap(ego, v_nom, delta, tracks, v_cur=0.0):
    """AEB-style speed cap from predicted conflicts between ego swept footprint and risk discs.
       tracks: list of (pos, vel, qvec[H], predpts[H,2] or None); learned predictors supply predpts."""
    xs, ys, ths = arc_poses(ego[0], ego[1], ego[2], v_nom, delta, TJ)
    cx, cy = xs + CEN * np.cos(ths), ys + CEN * np.sin(ths)
    cap = np.inf
    for (pos, vel, qvec, pp) in tracks:
        if pp is None:
            px, py = pos[0] + vel[0] * TJ, pos[1] + vel[1] * TJ
        else:
            px = np.interp(TJ, np.concatenate([[0.0], HOR]), np.concatenate([[pos[0]], pp[:, 0]]))
            py = np.interp(TJ, np.concatenate([[0.0], HOR]), np.concatenate([[pos[1]], pp[:, 1]]))
        rho = R_PED + np.interp(TJ, np.concatenate([[0.0], HOR]), np.concatenate([[min(0.15, qvec[0])], qvec]))
        hit = np.nonzero(dist_obb(px, py, cx, cy, ths) < rho)[0]
        if len(hit):
            d_conf = abs(v_nom) * TJ[hit[0]]
            d_eff = d_conf - 0.25 - max(abs(v_cur), 0.3) * LAT_STEPS * DT      # account for actuation latency
            cap = min(cap, math.sqrt(2 * A_COMFORT * max(d_eff, 0.0)))
    return cap


def phantom_cap(ego, v_nom, delta, lot):
    """Occlusion shield: a hidden pedestrian may emerge from any occluded gap at up to ~2 m/s.
       Cap speed such that the ego can still stop (incl. latency + emergence/detection time) before the corridor."""
    ec = np.array([ego[0] + CEN * math.cos(ego[2]), ego[1] + CEN * math.sin(ego[2])])
    G = lot.gaps
    near = np.abs(G[:, 0] - ego[0]) < 9.0
    S = np.arange(0.0, 3.01, 0.3)
    xs, ys, ths = arc_poses(ego[0], ego[1], ego[2], math.copysign(1.0, v_nom), delta, S)
    cx, cy = xs + CEN * np.cos(ths), ys + CEN * np.sin(ths)
    cap = np.inf
    a_b, t_r = PH['a_b'], PH['t_r']
    for gx, side in G[near]:
        my = 6.9 if side > 0 else -0.9
        if not seg_blocked(ec, np.array([gx, my]), lot.R_los):
            continue                                            # mouth observable -> no phantom
        y_edge = 6.0 if side > 0 else 0.0
        cy_pts = y_edge - side * np.linspace(0, PH['length'], 9)
        d = dist_obb(gx, cy_pts[:, None], cx[None, :], cy[None, :], ths[None, :])   # (P,S)
        hit = np.nonzero(np.any(d < PH['r'], axis=0))[0]
        if len(hit):
            s_c = S[hit[0]]
            if s_c <= 0.3:
                cap = min(cap, PH['floor'])                     # inside corridor: creep so that people can avoid / ego can stop
            else:
                v = -a_b * t_r + math.sqrt((a_b * t_r) ** 2 + 2 * a_b * max(s_c - 0.3, 0))
                cap = min(cap, max(PH['floor'], v))
    return cap


# ----------------------------------------------------------------------------- episode
class Context:
    def __init__(self, scenario="baseline"):
        self.scn_name, self.scn = scenario, SCENARIOS[scenario]
        self.lot = Lot(target=self.scn["target"], pitch=self.scn["pitch"], wall_x=self.scn.get("wall_x", 31.5), obst_x=self.scn.get("obst_x", 9.5))
        self.segs, self.plan_info = plan(self.lot)
        self.start = START
        self.ml, self.cf_ml = None, None          # learned predictor + normalised conformal state (see learn.py)
        self.nom_t, self.nom_x, self.T_nom = None, None, None
        r = run_episode(self, "none", 0, False, ped_free=True, rec=True)
        rec = np.array(r["rec"]["ego"])
        self.nom_t, self.nom_x, self.T_nom = np.arange(len(rec)) * DT, rec[:, 0], r["time"]


def run_episode(ctx, method, seed, shifted, cf_base=None, collect=False, rec=False, ped_free=False, tmax=110.0, persist=False):
    rng = np.random.default_rng(seed)
    lot, scn = ctx.lot, ctx.scn
    ctrl = PathTracker(ctx.segs)
    x, y, th = ctx.start
    v = delta = 0.0
    vq = deque([0.0] * LAT_STEPS)
    cf = None
    use_ml = method.startswith("ml")
    ml, noise_rng = ctx.ml, np.random.default_rng(seed + 777)
    if method in ("cp", "aci", "aci_occ", "ml_aci", "ml_aci_occ"):
        base = ctx.cf_ml if use_ml else cf_base
        cf = base if persist else copy.deepcopy(base)         # persist: ACI state carried across a driving session
        cf.adaptive = method not in ("cp",)
    # ---- pedestrian schedule (timed against nominal ego timeline so interactions occur)
    sched = []
    if not ped_free:
        for _ in range(1 + int(rng.random() < 0.4) + scn["extra_peds"]):
            t_rel = rng.uniform(2.0, 0.85 * ctx.T_nom)
            xf = np.interp(t_rel + 0.8, ctx.nom_t, ctx.nom_x)
            order = np.argsort(np.abs(lot.gaps[:, 0] - xf))[:3]
            gx, side = lot.gaps[order[rng.integers(3)]]
            spd = rng.uniform(0.9, 1.9)
            if scn["child"] > 0 and rng.random() < scn["child"]:
                spd = rng.uniform(1.9, 2.8)                          # child running between cars
            sched.append((int(t_rel / DT), gx, int(side), spd))
        sched.sort()
    peds, tracks, pend, preds = {}, {}, [], defaultdict(list)
    spawn_i, pid_ctr = 0, 0
    m = dict(collision=False, static_collision=False, min_clear=99.0, brake_events=0, hard_brake_steps=0,
             slow_steps=0, steps=0, cov=[], scores=defaultdict(list), train=[], cls=[], delta_hist=[], lamp_hist=[])
    cls_pending, dv_last, sig_side = [], 0.0, 0
    R_all, R_los = lot.R_all, lot.R_los
    capped_prev, R_rec = False, dict(ego=[], peds=[], cap=[], trk=[], lamp=[])
    n, finished = 0, False
    while n * DT < tmax:
        ec = np.array([x + CEN * math.cos(th), y + CEN * math.sin(th)])
        # ---- spawn pedestrians
        while spawn_i < len(sched) and sched[spawn_i][0] <= n:
            _, gx, side, spd = sched[spawn_i]
            peds[pid_ctr] = Ped(rng, gx, side, spd, shifted)
            peds[pid_ctr].n0 = n
            pid_ctr += 1
            spawn_i += 1
        # ---- perception: detections (with latency) -> Kalman tracks
        for pid, p in peds.items():
            if p.alive and ped_visible(ec, p.p, R_los, scn["range"]) and rng.random() > scn["dropout"]:
                pend.append((n + LAT_STEPS, pid, n, p.p + rng.normal(0, scn["sigma"], 2)))
        arrivals = [a for a in pend if a[0] == n]
        pend = [a for a in pend if a[0] > n]
        for tr in tracks.values():
            tr.predict()
        for _, pid, k, z in arrivals:
            if pid in tracks:
                tracks[pid].update(z)
            else:
                tracks[pid] = KF(z)
            for (hi, pred, qu, sg, ft, cvp) in preds.pop((pid, k), []):   # realised conformity scores
                sc = float(np.hypot(*(z - pred)))
                if cf is not None:
                    cf.observe(hi, sc / sg, qu / sg)               # normalised score (sg = 1 for non-learned methods)
                m["cov"].append((hi, float(sc > qu), qu))
                if collect:
                    m["scores"][hi].append(sc / sg)
                    if not use_ml:
                        m["train"].append((seed, hi, ft, z - cvp))
        tracks = {pid: tr for pid, tr in tracks.items() if tr.since < 15}
        mature = {pid: tr for pid, tr in tracks.items() if tr.n_upd >= 2}
        tlist, trk = [], []
        for pid, tr in mature.items():
            pos = tr.x[:2] + tr.x[2:] * LAT_STEPS * DT
            vel = tr.x[2:].copy()
            tr.vh.append(vel)
            cvp = pos[None, :] + vel[None, :] * HOR[:, None]       # constant-velocity forecast (H,2)
            sg, pp, ft = np.ones(len(HOR)), None, None
            if use_ml or collect:
                ft = ped_features(tr, pos, vel, ec, v, th, noise_rng.normal())
            if use_ml:
                off, sg, _p = ml.predict(ft)                       # learned correction + behaviour-aware difficulty
                pp = cvp + off
            if method == "fixed":
                qs = np.full(len(HOR), FIXED_MARGIN)
            elif cf is not None:
                qs = np.array([cf.radius(h) for h in range(len(HOR))]) * sg
            else:
                qs = np.zeros(len(HOR))
            tlist.append((pos, vel, qs, pp))
            trk.append((float(pos[0]), float(pos[1]), float(R_PED + qs[2])))
            if collect and not use_ml and n % 2 == 0:
                cls_pending.append((pid, n, ft))
            fc = cvp if pp is None else pp
            for hi in range(len(HOR)):
                preds[(pid, n + int(HSTEPS[hi]))].append((hi, fc[hi], float(qs[hi]), float(sg[hi]), ft, cvp[hi]))
        # ---- ego path tracker
        v_ref, delta_cmd = ctrl.step(x, y, th, v)
        # ---- ADAS supervisor
        cap = cap_t = ph_cap = np.inf
        if method != "none" and abs(v_ref) > 1e-3:
            v_nom = math.copysign(min(abs(v_ref), max(abs(v), 0.3) + 1.0), v_ref)   # realistic near-term ego speed
            if tlist and method != "ml_cal":
                cap = cap_t = track_conflict_cap((x, y, th), v_nom, delta, tlist, v)
            if method in ("aci_occ", "ml_aci_occ"):
                ph_cap = phantom_cap((x, y, th), v_nom, delta, lot)
                cap = min(cap, ph_cap)
        v_tgt = math.copysign(min(abs(v_ref), cap), v_ref) if v_ref != 0 else 0.0
        capped = abs(v_ref) > 0.1 and cap < abs(v_ref) - 0.3
        if capped and not capped_prev and tlist:
            m["brake_events"] += 1
        capped_prev = capped
        m["slow_steps"] += int(abs(v_ref) > 0.1 and cap < 0.7 * abs(v_ref))
        # ---- signalling policy: turn indicators (path look-ahead), hazard (risk state), brake, reverse lamps
        kap = ctrl.preview(12.0)
        if abs(kap) > 0.20:
            sig_side = 1 if kap > 0 else -1                           # latch indicator side
        elif abs(kap) < 0.10 and abs(delta) < 0.10:
            sig_side = 0                                              # self-cancel when steering returns to neutral
        hazard = bool((cap_t < abs(v_ref) - 1.0 and abs(v) > 0.5) or (abs(v) < 0.1 and cap_t < 0.2 and abs(v_ref) > 0.1)
                      or (ph_cap < 1.0 and abs(v_ref) > 0.1))
        lamp = (1 if sig_side > 0 else 0) | (2 if sig_side < 0 else 0) | (4 if hazard else 0) | (8 if dv_last < -0.03 else 0) | (16 if v_ref < -0.05 else 0)
        m["delta_hist"].append(delta)
        m["lamp_hist"].append(lamp)
        # ---- actuation (latency, accel limits, steering rate)
        vq.append(v_tgt)
        vt = vq.popleft()
        if vt * v < -1e-6:
            vt = 0.0
        a_lim = A_ACC if abs(vt) > abs(v) else A_BRK_MAX
        dv = float(np.clip(vt - v, -a_lim * DT, a_lim * DT))
        if dv < -4.0 * DT:
            m["hard_brake_steps"] += 1
        v += dv
        dv_last = dv
        delta += float(np.clip(delta_cmd - delta, -0.06, 0.06))
        x += v * math.cos(th) * DT
        y += v * math.sin(th) * DT
        th = wrap(th + v * math.tan(delta) / WB * DT)
        # ---- world update + collision checks
        ec = np.array([x + CEN * math.cos(th), y + CEN * math.sin(th)])
        for p in peds.values():
            if p.alive:
                d0 = float(dist_obb(p.p[0], p.p[1], ec[0], ec[1], th))
                p.step(rng, d0, v)
                d = float(dist_obb(p.p[0], p.p[1], ec[0], ec[1], th))
                m["min_clear"] = min(m["min_clear"], d - R_PED)
                if d < R_PED and abs(v) > 0.05:                  # contact caused by a moving ego
                    m["collision"] = True
        if pts_hit(ego_pts(x, y, th), R_all):
            m["static_collision"] = True
        m["steps"] += 1
        if rec:
            R_rec["ego"].append((x, y, th))
            R_rec["peds"].append({pid: p.p.copy() for pid, p in peds.items() if p.alive})
            R_rec["cap"].append(min(cap, 9.0))
            R_rec["trk"].append(trk)
            R_rec["lamp"].append(lamp)
        n += 1
        if m["collision"] or m["static_collision"]:
            break
        if ctrl.done and abs(v) < 0.05:
            finished = True
            break
    for pid, n_f, ft in cls_pending:                                  # behaviour-change labels (event within next 1.5 s)
        p = peds[pid]
        a = (n_f - p.n0) * DT
        m["cls"].append((seed, ft, int(any(a < e <= a + 1.5 for e in p.ev))))
    dl, lm = np.array(m["delta_hist"]), np.array(m["lamp_hist"])
    m["sig_comp"], m["sig_lead"] = None, None
    if len(dl):
        act = np.abs(dl) > 0.15
        ok = np.where(dl > 0, (lm & 1) > 0, (lm & 2) > 0) | ((lm & 4) > 0)
        if act.any():
            m["sig_comp"] = float(ok[act].mean())                    # turn-signal compliance while steering
            leads = []
            for i in np.nonzero(act & ~np.concatenate([[False], act[:-1]]))[0]:
                if i < 20:
                    continue                                       # ignore start-up tracking transient (first 2 s)
                j = i
                while j > 0 and ok[j - 1] and i - j < 80:
                    j -= 1
                leads.append((i - j) * DT)
            m["sig_lead"] = float(np.mean(leads)) if leads else None                    # mean indicator lead time before steering onset (s)
    g = ctx.lot.goal
    pos_err = math.hypot(x - g[0], y - g[1])
    head_err = abs(wrap(th - g[2]))
    m.update(time=n * DT, pos_err=pos_err, head_err=head_err,
             success=bool(finished and not m["collision"] and not m["static_collision"] and pos_err < 0.4 and head_err < 0.15))
    if rec:
        m["rec"] = R_rec
    m["scores"] = {k: v for k, v in m["scores"].items()}
    return m


# ----------------------------------------------------------------------------- benchmark
_G = {}


def _init(cf_base, ml=None, cf_ml=None):
    _G["ctx"] = Context()
    _G["ctx"].ml, _G["ctx"].cf_ml = ml, cf_ml
    _G["cf"] = cf_base


SESSION = 10      # consecutive episodes sharing one ACI state (a continuous drive session)


def _job(args):
    method, shifted, seeds = args
    out, cf = [], copy.deepcopy(_G["cf"])
    for seed in seeds:
        r = run_episode(_G["ctx"], method, seed, shifted, cf, persist=True)
        r.pop("scores", None)
        r["method"], r["shifted"], r["seed"] = method, shifted, seed
        out.append(r)
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    w = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - w) / d, (c + w) / d


METHODS = ["none", "aeb", "fixed", "cp", "aci", "aci_occ"]
ML_METHODS = ["ml_aci", "ml_aci_occ"]
LABEL = {"ml_aci": "Learned+ACI (ours)", "ml_aci_occ": "Learned+ACI+Occ. shield (ours)", "none": "No ADAS", "aeb": "Det. AEB", "fixed": "Fixed margin", "cp": "Static CP",
         "aci": "ACI-CP (ours)", "aci_occ": "ACI-CP+Occ. shield (ours)"}


def calibrate(ctx, n_cal):
    pools = [[] for _ in HOR]
    for s in range(n_cal):
        r = run_episode(ctx, "none", 10_000 + s, False, collect=True, tmax=ctx.T_nom * 1.1)
        for hi, v in r["scores"].items():
            pools[hi].extend(v)
    return pools


def train_ml(ctx, n_train, n_cal, log=print):
    """Logged drives -> (1) shadow-feature selection + GBM residual/difficulty models,
       (2) behaviour-change classifier (own feature selection) -> behaviour-aware normalised conformal scores,
       calibrated on disjoint drives."""
    from learn import train_behavior_classifier
    rows, cls_rows = [], []
    for s in range(n_train):
        r = run_episode(ctx, "none", 20_000 + s, False, collect=True, tmax=ctx.T_nom * 1.1)
        rows += r["train"]
        cls_rows += [(sd, ft, y) for sd, ft, y in r["cls"]]
    for s in range(n_train // 2):                              # erratic pedestrians: classifier needs both behaviours
        r = run_episode(ctx, "none", 30_000 + s, True, collect=True, tmax=ctx.T_nom * 1.1)
        cls_rows += [(sd, ft, y) for sd, ft, y in r["cls"]]
    log(f"[ml] {len(rows)} forecast rows, {len(cls_rows)} behaviour rows from logged drives")
    ml = train_predictor(rows, len(HOR), log=log)
    sel_c, ens_c, rep_c = train_behavior_classifier(cls_rows, log=log)
    useful = rep_c["brier"] < rep_c["brier_base"]                # validation gate: only scale by P(change) if it beats the prior
    rep_c["gated_on"] = bool(useful)
    log(f"[behaviour] validation gate: classifier {'ENABLED' if useful else 'DISABLED (does not beat prior-only Brier)'}")
    ml.set_classifier(sel_c, ens_c, rep_c, beta=1.0 if useful else 0.0)
    ctx.ml = ml
    pools = [[] for _ in HOR]
    for s in range(n_cal):                                    # disjoint calibration drives (never used for training)
        r = run_episode(ctx, "ml_cal", 10_000 + s, False, collect=True, tmax=ctx.T_nom * 1.1)
        for hi, v in r["scores"].items():
            pools[hi].extend(v)
    return ml, Conformal(pools)


SUITE_METHODS = ["none", "aeb", "fixed", "cp", "aci", "aci_occ"]


def run_suite(cf_base, ml, cf_ml, episodes, out, log=print):
    """Realistic scenario suite: calibration/training happen ONLY on the clear-weather baseline lot, so rain/night,
       rush hour (child runners), tight and different target slots are genuine distribution shifts."""
    methods = SUITE_METHODS + (ML_METHODS if ml else [])
    res = {}
    for name in SCENARIOS:
        cx = Context(name)
        cx.ml, cx.cf_ml = ml, cf_ml
        res[name] = {}
        for mth in methods:
            R, cf = [], None
            for i in range(episodes):
                if i % SESSION == 0:
                    cf = copy.deepcopy(cf_ml if mth.startswith("ml") else cf_base)
                R.append(run_episode(cx, mth, 5000 + i, False, cf, persist=True))
            ok = [r["time"] for r in R if r["success"]]
            sc = [r["sig_comp"] for r in R if r["sig_comp"] is not None]
            sl = [r["sig_lead"] for r in R if r["sig_lead"] is not None]
            res[name][mth] = dict(
                collision_rate=float(np.mean([r["collision"] for r in R])), success_rate=float(np.mean([r["success"] for r in R])),
                mean_time=float(np.mean(ok)) if ok else None,
                hazard_frac=float(np.mean([np.mean((np.array(r["lamp_hist"]) & 4) > 0) for r in R])),
                signal_compliance=float(np.mean(sc)) if sc else None, signal_lead_s=float(np.mean(sl)) if sl else None,
                coverage=float(1 - np.mean([c[1] for r in R for c in r["cov"]])) if mth in ("cp", "aci", "aci_occ", "ml_aci", "ml_aci_occ") and any(r["cov"] for r in R) else None)
        log(f"[suite] {name:12s} " + "  ".join(f"{m}:{100*res[name][m]['collision_rate']:.0f}%" for m in methods))
    json.dump(res, open(os.path.join(out, "scenarios.json"), "w"), indent=2)
    return res, methods


def make_suite_figure(res, methods, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = {"none": "#999999", "aeb": "#d95f02", "fixed": "#e6ab02", "cp": "#7570b3", "aci": "#1b9e77", "aci_occ": "#0b5fa5", "ml_aci": "#c2185b", "ml_aci_occ": "#6a1b9a"}
    names = list(res)
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.6))
    w = 0.8 / len(methods)
    for k, key, title in ((0, "collision_rate", "Pedestrian collision rate (%)"), (1, "mean_time", "Mean parking time of successful runs (s)")):
        for j, m in enumerate(methods):
            v = [(100 if key == "collision_rate" else 1) * (res[n][m][key] or 0) for n in names]
            ax[k].bar(np.arange(len(names)) + j * w, v, w, color=cols[m], label=LABEL[m] if k == 0 else None)
        ax[k].set_xticks(np.arange(len(names)) + 0.4 - w / 2)
        ax[k].set_xticklabels([n.replace("_", "\n") for n in names])
        ax[k].set_title(title)
    ax[0].legend(fontsize=7, ncol=2)
    plt.tight_layout()
    plt.savefig(os.path.join(out, "fig_scenarios.png"), dpi=140)
    plt.close()


def print_suite(res, methods):
    print("\n=== Scenario suite (nominal pedestrians; calibration on clear-weather baseline only) ===")
    print(f"{'scenario':13s}" + "".join(f"{m:>11s}" for m in methods) + "   (collision %)")
    for n, d in res.items():
        print(f"{n:13s}" + "".join(f"{100*d[m]['collision_rate']:11.1f}" for m in methods))
    print(f"{'':13s}" + "".join(f"{m:>11s}" for m in methods) + "   (mean time s)")
    for n, d in res.items():
        print(f"{n:13s}" + "".join(f"{(d[m]['mean_time'] or 0):11.1f}" for m in methods))


def main():
    ap = argparse.ArgumentParser(description="ConfPark benchmark")
    ap.add_argument("--episodes", type=int, default=100, help="Monte-Carlo episodes per method/condition")
    ap.add_argument("--cal", type=int, default=80, help="calibration episodes")
    ap.add_argument("--out", default="results")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--suite", action="store_true", help="also run the realistic scenario suite")
    ap.add_argument("--suite-only", action="store_true", help="run only the scenario suite")
    ap.add_argument("--suite-episodes", type=int, default=50)
    ap.add_argument("--ml", action="store_true", help="train learned predictor (feature selection + GBM) and benchmark it")
    ap.add_argument("--train", type=int, default=150, help="logged drives for ML training")
    ap.add_argument("--pareto", action="store_true", help="also sweep fixed margin and conformal alpha (fig_pareto.png, pareto.json)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    ctx = Context()
    print(f"[plan] {ctx.plan_info}  nominal parking time {ctx.T_nom:.1f}s")
    pools = calibrate(ctx, args.cal)
    print("[calib] scores/horizon:", [len(p) for p in pools], f"({time.time()-t0:.0f}s)")
    cf_base = Conformal(pools)
    print("[calib] static radii (m) at alpha=%.2f:" % ALPHA, np.round([cf_base.radius(h) for h in range(len(HOR))], 2))
    ml = cf_ml = None
    global METHODS
    if args.ml:
        ml, cf_ml = train_ml(ctx, args.train, args.cal)
        ctx.ml, ctx.cf_ml = ml, cf_ml
        json.dump(ml.report, open(os.path.join(args.out, "ml_report.json"), "w"), indent=2)
        make_ml_figure(ml.report, args.out)
        METHODS = METHODS + ML_METHODS
        print("[ml] normalised radii multipliers:", np.round([cf_ml.radius(h) for h in range(len(HOR))], 2))
    if args.suite_only:
        res, ms = run_suite(cf_base, ml, cf_ml, args.suite_episodes, args.out)
        print_suite(res, ms)
        make_suite_figure(res, ms, args.out)
        return
    jobs = [(mth, sh, list(range(1000 + b, 1000 + min(b + SESSION, args.episodes))))
            for sh in (False, True) for mth in METHODS for b in range(0, args.episodes, SESSION)]
    if args.workers > 1:
        import multiprocessing as mp
        with mp.Pool(args.workers, initializer=_init, initargs=(cf_base, ml, cf_ml)) as pool:
            res = [r for blk in pool.map(_job, jobs, chunksize=2) for r in blk]
    else:
        _init(cf_base, ml, cf_ml)
        res = []
        for i, j in enumerate(jobs):
            res.extend(_job(j))
            if (i + 1) % 20 == 0:
                print(f"  {i+1}/{len(jobs)} blocks  ({time.time()-t0:.0f}s)")
    summary = {}
    for sh in (False, True):
        for mth in METHODS:
            R = [r for r in res if r["method"] == mth and r["shifted"] == sh]
            N = len(R)
            col = sum(r["collision"] for r in R)
            suc = sum(r["success"] for r in R)
            cov = [c for r in R for c in r["cov"]]
            ok_t = [r["time"] for r in R if r["success"]]
            lo, hi = wilson(col, N)
            summary[f"{'shift' if sh else 'nominal'}|{mth}"] = dict(
                N=N, collision_rate=col / N, collision_ci=[lo, hi], success_rate=suc / N,
                mean_time_success=float(np.mean(ok_t)) if ok_t else None,
                mean_min_clearance=float(np.mean([r["min_clear"] for r in R if r["min_clear"] < 90]) if any(r["min_clear"] < 90 for r in R) else float("nan")),
                brake_events=float(np.mean([r["brake_events"] for r in R])),
                hard_brake_steps=float(np.mean([r["hard_brake_steps"] for r in R])),
                slow_fraction=float(np.mean([r["slow_steps"] / max(r["steps"], 1) for r in R])),
                coverage=float(1 - np.mean([c[1] for c in cov])) if cov and mth in ("cp", "aci", "aci_occ", "ml_aci", "ml_aci_occ") else None,
                mean_radius=float(np.mean([c[2] for c in cov])) if cov else None,
                coverage_by_h=[float(1 - np.mean([c[1] for c in cov if c[0] == h])) if any(c[0] == h for c in cov) else None for h in range(len(HOR))]
                if mth in ("cp", "aci", "aci_occ", "ml_aci", "ml_aci_occ") else None)
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=2)
    import csv
    with open(os.path.join(args.out, "episodes.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "shifted", "seed", "success", "collision", "static_collision", "time", "min_clear", "brake_events", "pos_err", "head_err"])
        for r in res:
            w.writerow([r["method"], int(r["shifted"]), r["seed"], int(r["success"]), int(r["collision"]), int(r["static_collision"]),
                        round(r["time"], 1), round(r["min_clear"], 3), r["brake_events"], round(r["pos_err"], 3), round(r["head_err"], 3)])
    print_table(summary)
    make_figures(ctx, cf_base, summary, args.out)
    if args.suite:
        res, ms = run_suite(cf_base, ml, cf_ml, args.suite_episodes, args.out)
        print_suite(res, ms)
        make_suite_figure(res, ms, args.out)
    if args.pareto:
        run_pareto(ctx, pools, args.episodes, args.out)
    print(f"done in {time.time()-t0:.0f}s -> {args.out}/")



def run_pareto(ctx, pools, n, out, margins=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.4), alphas=(0.2, 0.1, 0.05, 0.02, 0.01)):
    """Safety/efficiency Pareto fronts on shifted pedestrians: fixed margin sweep vs conformal alpha sweeps."""
    global FIXED_MARGIN
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def cell(method, cf0):
        R = []
        for b in range(0, n, SESSION):
            cf = copy.deepcopy(cf0)
            R += [run_episode(ctx, method, 1000 + s, True, cf, persist=True) for s in range(b, min(b + SESSION, n))]
        col = sum(r["collision"] for r in R)
        ok = [r["time"] for r in R if r["success"]]
        lo, hi = wilson(col, len(R))
        return [round(100 * col / len(R), 1), round(float(np.mean(ok)), 1) if ok else None, round(100 * lo, 1), round(100 * hi, 1)]

    P = {"n": n, "fixed": [], "cp": [], "aci": [], "aci_occ": []}
    old = FIXED_MARGIN
    for m in margins:
        FIXED_MARGIN = m
        P["fixed"].append([m] + cell("fixed", Conformal(pools)))
    FIXED_MARGIN = old
    for al in alphas:
        for meth in ("cp", "aci", "aci_occ"):
            P[meth].append([al] + cell(meth, Conformal(pools, alpha=al)))
        print(f"  pareto alpha={al} done")
    json.dump(P, open(os.path.join(out, "pareto.json"), "w"), indent=2)
    sty = {"fixed": ("#e6ab02", "Fixed margin (m)"), "cp": ("#7570b3", "Static CP (alpha)"), "aci": ("#1b9e77", "ACI-CP (alpha)"), "aci_occ": ("#0b5fa5", "ACI-CP + occlusion shield (alpha)")}
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    for k, (col, lab) in sty.items():
        pts = [p for p in P[k] if p[2] is not None]
        ax.errorbar([p[2] for p in pts], [p[1] for p in pts], yerr=[[p[1] - p[3] for p in pts], [p[4] - p[1] for p in pts]], fmt="-o", color=col, label=lab, capsize=2, lw=1.6, ms=5)
        for p in pts:
            ax.annotate(f"{p[0]:g}", (p[2], p[1]), textcoords="offset points", xytext=(4, 4), fontsize=7, color=col)
    ax.set_xlabel("mean parking time of successful runs (s)")
    ax.set_ylabel("pedestrian collision rate (%)")
    ax.set_title(f"Safety-efficiency Pareto fronts, erratic pedestrians (n={n}/point, 95% Wilson)")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(out, "fig_pareto.png"), dpi=140)
    plt.close()
    return P


def print_table(S):
    for cond in ("nominal", "shift"):
        print(f"\n=== {'In-distribution' if cond=='nominal' else 'Distribution-shifted (erratic) pedestrians'} ===")
        print(f"{'method':28s} {'coll%':>6s} {'succ%':>6s} {'time(s)':>8s} {'clear(m)':>9s} {'brk/ep':>7s} {'slow%':>6s} {'cov':>6s}")
        for mth in METHODS:
            s = S[f"{cond}|{mth}"]
            t = f"{s['mean_time_success']:.1f}" if s["mean_time_success"] else "-"
            cv = f"{s['coverage']:.2f}" if s["coverage"] is not None else "-"
            print(f"{LABEL[mth]:28s} {100*s['collision_rate']:6.1f} {100*s['success_rate']:6.1f} {t:>8s} "
                  f"{s['mean_min_clearance']:9.2f} {s['brake_events']:7.2f} {100*s['slow_fraction']:6.1f} {cv:>6s}")


# ----------------------------------------------------------------------------- figures
def make_figures(ctx, cf_base, S, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, Circle
    cols = {"ml_aci": "#c2185b", "ml_aci_occ": "#6a1b9a", "none": "#999999", "aeb": "#d95f02", "fixed": "#e6ab02", "cp": "#7570b3", "aci": "#1b9e77", "aci_occ": "#0b5fa5"}
    # Fig 1: safety vs efficiency
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for j, cond in enumerate(("nominal", "shift")):
        for mth in METHODS:
            s = S[f"{cond}|{mth}"]
            lo, hi = s["collision_ci"]
            ax[0].bar(j * 7 + METHODS.index(mth), 100 * s["collision_rate"], color=cols[mth], label=LABEL[mth] if j == 0 else None,
                      yerr=[[100 * s["collision_rate"] - 100 * lo], [100 * hi - 100 * s["collision_rate"]]], capsize=2)
            if s["mean_time_success"]:
                ax[1].bar(j * 7 + METHODS.index(mth), s["mean_time_success"], color=cols[mth])
    for a, t, yl in ((ax[0], "Pedestrian collision rate (95% Wilson CI)", "%"), (ax[1], "Mean parking time (successful runs)", "s")):
        a.set_xticks([2.5, 9.5])
        a.set_xticklabels(["In-distribution", "Shifted (erratic)"])
        a.set_title(t)
        a.set_ylabel(yl)
    ax[0].legend(fontsize=7)
    for mth in METHODS:
        xs = [S[f"{c}|{mth}"]["collision_rate"] * 100 for c in ("nominal", "shift")]
        ts = [S[f"{c}|{mth}"]["mean_time_success"] or np.nan for c in ("nominal", "shift")]
        ax[2].scatter(ts, xs, c=cols[mth], s=60, marker="o", label=LABEL[mth])
    ax[2].set_xlabel("mean parking time (s)")
    ax[2].set_ylabel("collision rate (%)")
    ax[2].set_title("Safety-efficiency trade-off (both conditions)")
    plt.tight_layout()
    plt.savefig(os.path.join(out, "fig_safety_efficiency.png"), dpi=140)
    plt.close()
    # Fig 2: coverage vs horizon
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for j, cond in enumerate(("nominal", "shift")):
        for mth in ("cp", "aci", "ml_aci"):
            if f"{cond}|{mth}" not in S:
                continue
            c = S[f"{cond}|{mth}"]["coverage_by_h"]
            if c:
                ax[j].plot(HOR, c, "-o", color=cols[mth], label=LABEL[mth])
        ax[j].axhline(1 - ALPHA, color="k", ls="--", lw=1, label="target 1-α")
        ax[j].set_ylim(0.4, 1.02)
        ax[j].set_xlabel("prediction horizon (s)")
        ax[j].set_title("In-distribution" if cond == "nominal" else "Distribution shift")
        ax[j].set_ylabel("empirical coverage")
        ax[j].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out, "fig_coverage.png"), dpi=140)
    plt.close()
    # Fig 3: scenario snapshot with proposed method (seed with a braking interaction)
    best = None
    for sd in range(1000, 1060):
        r = run_episode(ctx, "aci_occ", sd, True, cf_base, rec=True)
        if r["brake_events"] >= 1 and not r["collision"]:
            best = r
            break
    best = best or r
    E = np.array(best["rec"]["ego"])
    fig, ax = plt.subplots(figsize=(13, 5.2))
    for R in ctx.lot.cars:
        ax.add_patch(Rectangle((R[0], R[2]), R[1] - R[0], R[3] - R[2], fc="#c9c9c9", ec="k", lw=0.5))
    R = ctx.lot.obstacle[0]
    ax.add_patch(Rectangle((R[0], R[2]), R[1] - R[0], R[3] - R[2], fc="#d95f02", ec="k"))
    for seg in ctx.segs:
        ax.plot(seg["pts"][:, 0], seg["pts"][:, 1], "--" if seg["dir"] < 0 else "-", lw=1, color="#1b9e77")
    ax.plot(E[:, 0], E[:, 1], color="#0b5fa5", lw=2, label="ego (rear axle)")
    caps = np.array(best["rec"]["cap"])
    slow = np.nonzero(caps < 1.0)[0]
    ax.scatter(E[slow, 0], E[slow, 1], s=6, c="r", label="speed-shield / AEB active", zorder=5)
    pcol = {}
    for t, d in enumerate(best["rec"]["peds"]):
        for pid, p in d.items():
            ax.plot(p[0], p[1], ".", color=["#e7298a", "#66a61e"][pid % 2], ms=3)
    g = ctx.lot.goal
    ax.add_patch(Rectangle((g[0] - 0.925, g[1] - 5.4 + 0.9 + 0), 1.85, 4.5, fc="none", ec="#0b5fa5", lw=1.5, ls=":"))
    ax.set_xlim(0, 32)
    ax.set_ylim(-5.5, 11.5)
    ax.set_aspect("equal")
    ax.set_title("ConfPark scenario: Hybrid-A* + reverse-in, pedestrians (pink/green) emerging from occluded gaps")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(out, "fig_scenario.png"), dpi=140)
    plt.close()


def make_ml_figure(report, out):
    """Feature-selection stability + held-out accuracy of the learned corrector."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names, freq, sel = report["features"], np.array(report["freq"]), set(report["selected"])
    o = np.argsort(freq)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    ax[0].barh([names[i] for i in o], freq[o], color=["#1b9e77" if names[i] in sel else "#bbbbbb" for i in o])
    ax[0].axvline(0.7, color="k", ls="--", lw=1)
    ax[0].set_xlabel("selection frequency (beats best shadow AND 1% effect floor)")
    ax[0].set_title("Shadow-feature stability selection (green = kept)")
    H = report["horizons"]
    ax[1].plot(HOR, [h["mae_cv"] for h in H], "-o", color="#d95f02", label="Kalman constant velocity")
    ax[1].plot(HOR, [h["mae_ml"] for h in H], "-o", color="#6a1b9a", label="+ GBM correction (selected features)")
    if "mae_all" in H[0]:
        ax[1].plot(HOR, [h["mae_all"] for h in H], "--s", color="#888888", ms=4, label="+ GBM correction (all features, ablation)")
    ax[1].set_xlabel("prediction horizon (s)")
    ax[1].set_ylabel("held-out MAE (m)")
    ax[1].set_title("Held-out forecast error (unseen drives)")
    ax[1].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out, "fig_ml_selection.png"), dpi=140)
    plt.close()


if __name__ == "__main__":
    main()
