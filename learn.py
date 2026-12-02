"""
learn.py - learned pedestrian-motion correction with feature selection (numpy only)
==================================================================================
Unique components
  1. Shadow-feature STABILITY SELECTION (Boruta-style x bootstrap stability, episode-grouped):
     every real feature is compared with a column-permuted "shadow" copy; a feature is kept only if its
     held-out permutation importance beats the best shadow in >= `thr` of B group-resampled rounds.
     Canary features (pure noise, irrelevant ego heading) are injected to prove the selector rejects them.
  2. GBM residual corrector: depth-2 gradient-boosted trees (own numpy implementation) that learn the
     error of the constant-velocity Kalman prediction, per horizon and per axis.
  3. DIFFICULTY model (locally-adaptive conformal): a second GBM, trained on cross-fitted out-of-fold
     errors, predicts how hard each pedestrian state is to forecast. Conformity scores are normalised by it,
     so the conformal radius is  r = sigma_hat(x) * q_alpha  (small for steady walkers, large for erratic ones).
"""
import math
from collections import deque
import numpy as np

DT = 0.1
FEATS = ["speed", "vx", "vy", "accel", "turn_rate", "track_age", "d_ego", "closing_speed", "dist_to_mouth",
         "in_row", "vel_cov", "since_update", "ego_speed", "ttc_proxy", "ego_heading", "canary_noise"]


def ped_features(tr, pos, vel, ego_c, ego_v, ego_th, noise):
    """Feature vector for one tracked pedestrian. tr.vh is the deque of recent velocity estimates."""
    sp = math.hypot(vel[0], vel[1])
    old = tr.vh[0] if len(tr.vh) >= 5 else vel
    span = DT * max(len(tr.vh), 1)
    accel = math.hypot(vel[0] - old[0], vel[1] - old[1]) / span
    so = math.hypot(old[0], old[1])
    turn = 0.0
    if sp > 0.2 and so > 0.2:
        turn = abs((math.atan2(vel[1], vel[0]) - math.atan2(old[1], old[0]) + math.pi) % (2 * math.pi) - math.pi) / span
    dx, dy = pos[0] - ego_c[0], pos[1] - ego_c[1]
    d = math.hypot(dx, dy) + 1e-6
    closing = -(vel[0] * dx + vel[1] * dy) / d
    ym = min(abs(pos[1] - 6.0), abs(pos[1]))
    return np.array([sp, vel[0], vel[1], accel, turn, tr.n_upd, d, closing, ym, float(pos[1] > 6.0 or pos[1] < 0.0),
                     tr.P[2, 2] + tr.P[3, 3], tr.since, abs(ego_v), min(d / max(closing, 0.1), 10.0), ego_th, noise])


# ----------------------------------------------------------------------------- gradient boosting
class GBM:
    def __init__(self, n_trees=40, depth=2, lr=0.15, n_bins=16, min_leaf=25, subsample=0.8, seed=0):
        self.n_trees, self.depth, self.lr, self.n_bins = n_trees, depth, lr, n_bins
        self.min_leaf, self.subsample, self.seed = min_leaf, subsample, seed
        self.nmax = 2 ** (depth + 1) - 1

    def _grow(self, Xb, r, idx, depth, T):
        nid = len(T["feat"])
        for k, v in (("feat", 0), ("thr", np.inf), ("left", nid), ("right", nid), ("val", float(r[idx].mean()) if len(idx) else 0.0)):
            T[k].append(v)
        n = len(idx)
        if depth == 0 or n < 2 * self.min_leaf:
            return nid
        g, S, best = r[idx], r[idx].sum(), (1e-12, None, None)
        for j in range(Xb.shape[1]):
            nb = len(self.edges[j]) + 1
            if nb < 2:
                continue
            sg = np.bincount(Xb[idx, j], weights=g, minlength=nb)
            cn = np.bincount(Xb[idx, j], minlength=nb)
            cs, cc = np.cumsum(sg)[:-1], np.cumsum(cn)[:-1]
            ok = (cc >= self.min_leaf) & (n - cc >= self.min_leaf)
            if not ok.any():
                continue
            gain = np.where(ok, cs ** 2 / np.maximum(cc, 1) + (S - cs) ** 2 / np.maximum(n - cc, 1), -1.0) - S * S / n
            k = int(np.argmax(gain))
            if gain[k] > best[0]:
                best = (gain[k], j, k)
        if best[1] is None:
            return nid
        j, k = best[1], best[2]
        T["feat"][nid], T["thr"][nid] = j, float(self.edges[j][k])
        T["left"][nid] = self._grow(Xb, r, idx[Xb[idx, j] <= k], depth - 1, T)
        T["right"][nid] = self._grow(Xb, r, idx[Xb[idx, j] > k], depth - 1, T)
        return nid

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        n, F = X.shape
        self.edges = [np.unique(np.quantile(X[:, j], np.linspace(0, 1, self.n_bins + 1)[1:-1])) for j in range(F)]
        Xb = np.stack([np.searchsorted(self.edges[j], X[:, j], side="left") for j in range(F)], 1)
        self.base = float(y.mean())
        r = y - self.base
        arr = {k: np.zeros((self.n_trees, self.nmax), dtype=float if k in ("thr", "val") else int) for k in ("feat", "thr", "left", "right", "val")}
        for t in range(self.n_trees):
            idx = np.nonzero(rng.random(n) < self.subsample)[0]
            T = {k: [] for k in arr}
            self._grow(Xb, r, idx, self.depth, T)
            m = len(T["feat"])
            for k in arr:
                arr[k][t, :m] = T[k]
            arr["thr"][t, m:] = np.inf
            arr["left"][t, m:] = arr["right"][t, m:] = np.arange(m, self.nmax)
            r = r - self.lr * self._eval({k: v[t:t + 1] for k, v in arr.items()}, X)[:, 0]
        self.arr = arr
        return self

    @staticmethod
    def _eval(arr, X):
        """per-tree outputs, shape (n, n_trees)"""
        n, T = X.shape[0], arr["feat"].shape[0]
        node = np.zeros((n, T), dtype=int)
        tt = np.arange(T)[None, :]
        for _ in range(8):
            f, th = arr["feat"][tt, node], arr["thr"][tt, node]
            go = X[np.arange(n)[:, None], f] <= th
            nxt = np.where(go, arr["left"][tt, node], arr["right"][tt, node])
            if np.array_equal(nxt, node):
                break
            node = nxt
        return arr["val"][tt, node]

    def predict(self, X):
        return self.base + self.lr * self._eval(self.arr, X).sum(1)


class PackedEnsemble:
    """All GBMs (same depth/#trees) packed for fast single-sample inference (~0.3 ms for 21 models)."""

    def __init__(self, models):
        self.M, self.T = len(models), models[0].arr["feat"].shape[0]
        self.lr = models[0].lr
        self.base = np.array([m.base for m in models])
        self.arr = {k: np.concatenate([m.arr[k] for m in models], 0) for k in models[0].arr}
        self.tt = np.arange(self.M * self.T)

    def predict_one(self, x):
        node = np.zeros(self.M * self.T, dtype=int)
        for _ in range(8):
            f, th = self.arr["feat"][self.tt, node], self.arr["thr"][self.tt, node]
            nxt = np.where(x[f] <= th, self.arr["left"][self.tt, node], self.arr["right"][self.tt, node])
            if np.array_equal(nxt, node):
                break
            node = nxt
        return self.base + self.lr * self.arr["val"][self.tt, node].reshape(self.M, self.T).sum(1)


# ----------------------------------------------------------------------------- feature selection
def _perm_importance(model, X, y, rng, reps=2):
    base = np.mean((model.predict(X) - y) ** 2)
    imp = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        for _ in range(reps):
            Xp = X.copy()
            Xp[:, j] = X[rng.permutation(len(X)), j]
            imp[j] += (np.mean((model.predict(Xp) - y) ** 2) - base) / reps
    return imp, base


def shadow_stability_selection(X, y, groups, names, forced=(), B=14, thr=0.7, min_rel=0.01, seed=0):
    """A feature scores a hit in a round only if its held-out permutation importance beats BOTH the best shadow
    column AND an effect-size floor (`min_rel` x validation MSE). The floor stops the test degenerating to
    'importance > 0' when every shadow importance is clipped at zero."""
    rng = np.random.default_rng(seed)
    F, ug = X.shape[1], np.unique(groups)
    hits, imp_sum, sh_sum = np.zeros(F), np.zeros(F), 0.0
    for b in range(B):
        perm = rng.permutation(ug)
        tr_g, va_g = perm[: len(ug) // 2], perm[len(ug) // 2: int(len(ug) * 0.8)]
        tr, va = np.isin(groups, tr_g), np.isin(groups, va_g)
        Xs = np.column_stack([X, X[rng.permutation(len(X))]])          # real + shadow columns
        gb = GBM(n_trees=30, seed=b).fit(Xs[tr], y[tr])
        imp, base = _perm_importance(gb, Xs[va], y[va], rng)
        cut = max(imp[F:].max(), 0.0, min_rel * base)
        hits += imp[:F] > cut
        imp_sum += imp[:F]
        sh_sum += cut
    freq = hits / B
    sel = [i for i in range(F) if freq[i] >= thr or names[i] in forced]
    return sel, freq, imp_sum / B, sh_sum / B


# ----------------------------------------------------------------------------- predictor
def auc_score(y, s):
    u, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]
    n1 = float(y.sum()); n0 = len(y) - n1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


def train_behavior_classifier(rows, names=FEATS, B=14, thr=0.7, min_rel=0.003, log=print):
    """rows: (episode_id, feature_vector, label) - label = pedestrian changes behaviour (stop/turn/speed change) within 1.5 s."""
    ep = np.array([r[0] for r in rows]); X = np.array([r[1] for r in rows]); y = np.array([r[2] for r in rows], dtype=float)
    sel, freq, imp, sh = shadow_stability_selection(X, y, ep, list(names), B=B, thr=thr, min_rel=min_rel)
    if not sel:
        sel = [int(np.argmax(freq))]
    log(f"[behaviour] kept {len(sel)}/{len(names)}: {[names[i] for i in sel]}   base rate {y.mean():.3f}")
    ue = np.unique(ep); va = np.isin(ep, ue[int(len(ue) * 0.8):])
    m = GBM(n_trees=60, depth=2, seed=5).fit(X[~va][:, sel], y[~va])
    p = np.clip(m.predict(X[va][:, sel]), 0, 1)
    p_all = np.clip(GBM(n_trees=60, depth=2, seed=5).fit(X[~va], y[~va]).predict(X[va]), 0, 1)     # ablation: no selection
    rep = dict(auc_all=auc_score(y[va], p_all), n_all=len(names), selected=[names[i] for i in sel], freq=freq.tolist(), base_rate=float(y.mean()), auc=auc_score(y[va], p),
               brier=float(np.mean((p - y[va]) ** 2)), brier_base=float(np.mean((y.mean() - y[va]) ** 2)), n=len(rows))
    log(f"[behaviour] held-out AUC {rep['auc']:.3f} (all {len(names)} feats: {rep['auc_all']:.3f})   Brier {rep['brier']:.4f} (prior-only {rep['brier_base']:.4f})")
    final = GBM(n_trees=60, depth=2, seed=5).fit(X[:, sel], y)
    return sel, PackedEnsemble([final]), rep


class LearnedPredictor:
    def __init__(self, sel, names, ens, n_h, report):
        self.sel, self.names, self.ens, self.n_h, self.report = sel, names, ens, n_h, report
        self.cls, self.sel_cls, self.beta = None, None, 1.0

    def set_classifier(self, sel, ens, report, beta=1.0):
        self.sel_cls, self.cls, self.beta = sel, ens, beta
        self.report["behavior"] = report

    def predict(self, feat):
        o = self.ens.predict_one(feat[self.sel]).reshape(self.n_h, 3)
        sig, p = np.maximum(o[:, 2], 0.15), 0.0
        if self.cls is not None:                          # behaviour-aware normalisation: sigma * (1 + beta * P(behaviour change))
            p = float(np.clip(self.cls.predict_one(feat[self.sel_cls])[0], 0.0, 1.0))
            sig = sig * (1.0 + self.beta * p)
        return o[:, :2], sig, p


def train_predictor(rows, n_h, names=FEATS, B=14, thr=0.7, log=print):
    """rows: list of (episode_id, horizon_idx, feature_vector, residual_xy) where residual = measurement - CV prediction."""
    ep = np.array([r[0] for r in rows]); hi = np.array([r[1] for r in rows])
    X = np.array([r[2] for r in rows]); R = np.array([r[3] for r in rows])
    mag = np.hypot(R[:, 0], R[:, 1])
    # ---- 1. feature selection (horizon is appended as a forced, non-deployed context column)
    Xs = np.column_stack([X, hi.astype(float)])
    sel, freq, imp, sh = shadow_stability_selection(Xs, mag, ep, list(names) + ["horizon"], forced=("horizon",), B=B, thr=thr)
    sel = [i for i in sel if i < len(names)]
    log(f"[select] kept {len(sel)}/{len(names)}: {[names[i] for i in sel]}")
    log(f"[select] rejected: {[names[i] for i in range(len(names)) if i not in sel]}")
    # ---- 2. per-horizon residual + difficulty models
    ueps = np.unique(ep)
    val_eps = ueps[int(len(ueps) * 0.85):]
    isval = np.isin(ep, val_eps)
    models, rep = [], dict(horizons=[])
    for h in range(n_h):
        mh = hi == h
        Xh, Rh, eh = X[mh][:, sel], R[mh], ep[mh]
        Xh_all = X[mh]
        tr, va = ~isval[mh], isval[mh]
        # cross-fitted out-of-fold errors for the difficulty model
        folds = np.isin(eh, ueps[::2])
        oof = np.zeros_like(Rh)
        for f in (folds, ~folds):
            for a in range(2):
                m = GBM(seed=h).fit(Xh[tr & ~f], Rh[tr & ~f, a])
                oof[f & tr, a] = Rh[f & tr, a] - m.predict(Xh[f & tr])
        sig = GBM(seed=100 + h).fit(Xh[tr], np.hypot(oof[tr, 0], oof[tr, 1]))
        mx, my = GBM(seed=h).fit(Xh[tr], Rh[tr, 0]), GBM(seed=h + 50).fit(Xh[tr], Rh[tr, 1])
        # held-out evaluation
        pr = np.column_stack([mx.predict(Xh[va]), my.predict(Xh[va])])
        e_cv = np.hypot(Rh[va, 0], Rh[va, 1]).mean()
        e_ml = np.hypot(*(Rh[va] - pr).T).mean()
        pa = np.column_stack([GBM(seed=h).fit(Xh_all[tr], Rh[tr, 0]).predict(Xh_all[va]),
                              GBM(seed=h + 50).fit(Xh_all[tr], Rh[tr, 1]).predict(Xh_all[va])])      # ablation: no selection
        e_all = np.hypot(*(Rh[va] - pa).T).mean()
        sg = sig.predict(Xh[va])
        corr = float(np.corrcoef(sg, np.hypot(*(Rh[va] - pr).T))[0, 1])
        rep["horizons"].append(dict(h=h, mae_cv=float(e_cv), mae_ml=float(e_ml), mae_all=float(e_all), sigma_corr=corr, n_val=int(va.sum())))
        # deploy: refit residual models on all data
        mx, my = GBM(seed=h).fit(Xh, Rh[:, 0]), GBM(seed=h + 50).fit(Xh, Rh[:, 1])
        models += [mx, my, sig]
        log(f"[train] h={h}: held-out MAE  CV={e_cv:.3f} m -> ML(selected)={e_ml:.3f} m  ML(all feats)={e_all:.3f} m  difficulty-corr={corr:.2f}")
    rep.update(features=list(names), selected=[names[i] for i in sel], freq=freq[:len(names)].tolist(),
               importance=imp[:len(names)].tolist(), selection_cut=float(sh), n_rows=len(rows))
    return LearnedPredictor(sel, list(names), PackedEnsemble(models), n_h, rep)
