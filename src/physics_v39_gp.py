# -*- coding: utf-8 -*-
"""GP search on the five record-random UCI splits (version 3.9): DCSR, SR-uncon
and the V0-V3 ablation. The fronts in archives/random were written by this script."""
import json
import os
import platform
import time
import warnings
from math import fsum

import numpy as np
import pandas as pd
import scipy

import study_paths

warnings.filterwarnings("ignore")

DATA_PATH = str(study_paths.UCI)
OUT_DIR = str(study_paths.BUILD / "fresh_random")
SEEDS = [int(s) for s in os.environ.get("V39_SEEDS", "42,0,1,7,2024").split(",")]
GP_POP, GP_GEN, GP_POP_AB, GP_GEN_AB = 600, 45, 300, 20
RUN_DIR = os.path.join(OUT_DIR, "runs")
os.makedirs(RUN_DIR, exist_ok=True)

# ==============================================================================
# 1  Data and dimensionless groups
# ==============================================================================
T_REF, EPS = 28.0, 1e-9
PI_NAMES = ["wc", "scm_r", "slag_f", "sp_r", "ab", "sand", "t"]
RAW_NAMES = ["wc", "BFS", "FA", "SP", "CA", "FIA", "Age"]
MONOTONE = [("wc", -1), ("t", +1)]
RAW_MONO = [("wc", -1), ("Age", +1)]
_AL = {"wc": ["w/c", "wc", "watercementratio"],
       "BFS": ["blastfurnaceslag", "bfs", "slag", "groundgranulatedblastfurnaceslag"],
       "FA": ["flyashcomponent", "flyash", "fa"],
       "SP": ["superplasticizercomponent", "superplasticizer", "sp"],
       "CA": ["coarseaggregatecomponent", "coarseaggregate", "ca"],
       "FIA": ["fineaggregatecomponent", "fineaggregate", "fia", "sand"],
       "Age": ["ageindays", "age", "curingage"],
       "fc": ["strength", "fc", "compressivestrength", "cs"]}


def _n(c): return str(c).strip().lower().replace(" ", "").replace("_", "").replace("/", "")


def load_data(path):
    df = pd.read_excel(path) if str(path).lower().endswith((".xls", ".xlsx")) else pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    nm = {_n(c): c for c in df.columns}; out = {}
    for k, al in _AL.items():
        for a in al:
            if _n(a) in nm: out[k] = nm[_n(a)]; break
    if "wc" not in out:
        w = next((nm[k] for k in nm if k in ("water", "watercontent")), None)
        c = next((nm[k] for k in nm if k in ("cement", "cementcontent")), None)
        if w and c:
            df["__wc__"] = df[w].astype(float) / np.maximum(df[c].astype(float), EPS); out["wc"] = "__wc__"
    miss = set(_AL) - set(out)
    if miss: raise ValueError(f"missing columns {miss}; found {list(df.columns)}")
    return pd.DataFrame({k: df[v].astype(float).values for k, v in out.items()})


def build_pi(df):
    wc = df["wc"].values
    BFS, FA, SP = df["BFS"].values, df["FA"].values, df["SP"].values
    CA, FIA, A = df["CA"].values, df["FIA"].values, df["Age"].values
    scm = BFS + FA
    cols = {"wc": wc, "scm_r": scm / (scm + CA + EPS), "slag_f": BFS / (scm + EPS), "sp_r": SP / 400.0,
            "ab": (CA + FIA) / 1000.0 - scm / 400.0, "sand": FIA / (CA + FIA + EPS), "t": A / T_REF}
    return pd.DataFrame(cols)[PI_NAMES], df["fc"].values


# ==============================================================================
# 2  GP engine. Sums, fitness comparison and constant refinement are written so
#    that the search does not depend on the BLAS kernel or SIMD summation order.
# ==============================================================================
_CLIP = 1e6
def _pdiv(a, b): return np.where(np.abs(b) < 1e-9, 1., a / np.where(np.abs(b) < 1e-9, 1., b))
def _plog(a): return np.log(np.maximum(np.abs(a), 1e-9))
def _psqrt(a): return np.sqrt(np.maximum(a, 0.))
def _pexp(a): return np.exp(np.clip(a, -30, 30))
def _pinv(a): return _pdiv(np.ones_like(a), a)

BIN = {"add": (np.add, "({0} + {1})", 1), "sub": (np.subtract, "({0} - {1})", 1),
       "mul": (np.multiply, "({0}*{1})", 1), "div": (_pdiv, "({0}/{1})", 2)}
UNA = {"neg": (np.negative, "(-{0})", 1), "sqrt": (_psqrt, "sqrt({0})", 2),
       "log": (_plog, "log({0})", 2), "exp": (_pexp, "exp({0})", 3),
       "inv": (_pinv, "(1/{0})", 2), "sq": (np.square, "({0})^2", 2)}
SIG = 9                                   # significant digits kept when fitness values are compared


def _q(v):
    # Round to SIG significant digits so that last-bit differences do not change the ranking.
    return float(f"{v:.{SIG}g}") if np.isfinite(v) else v


def _mean(a):
    # Exactly rounded mean (math.fsum).
    return fsum(np.asarray(a, float).ravel().tolist()) / a.size


def ev(nd, X):
    t = nd[0]
    if t == "c": return np.full(X.shape[0], nd[1], float)
    if t == "v": return X[:, nd[1]]
    if t == "u": return np.clip(UNA[nd[1]][0](ev(nd[2], X)), -_CLIP, _CLIP)
    return np.clip(BIN[nd[1]][0](ev(nd[2], X), ev(nd[3], X)), -_CLIP, _CLIP)


def _is_negc(nd): return nd[0] == "c" and nd[1] < 0


def sx(nd, nm):
    t = nd[0]
    if t == "c": return f"{nd[1]:.3g}"
    if t == "v": return nm[nd[1]]
    if t == "u": return UNA[nd[1]][1].format(sx(nd[2], nm))
    op = nd[1]
    if op in ("add", "sub") and _is_negc(nd[3]):
        flip = "sub" if op == "add" else "add"
        return BIN[flip][1].format(sx(nd[2], nm), f"{abs(nd[3][1]):.3g}")
    return BIN[op][1].format(sx(nd[2], nm), sx(nd[3], nm))


def sx_full(nd, nm):
    t = nd[0]
    if t == "c": return repr(float(nd[1]))
    if t == "v": return nm[nd[1]]
    if t == "u": return UNA[nd[1]][1].format(sx_full(nd[2], nm))
    return BIN[nd[1]][1].format(sx_full(nd[2], nm), sx_full(nd[3], nm))


def cxty(nd):
    t = nd[0]
    if t in ("c", "v"): return 1
    if t == "u": return UNA[nd[1]][2] + cxty(nd[2])
    return BIN[nd[1]][2] + cxty(nd[2]) + cxty(nd[3])


def nds(nd, p=()):
    yield p, nd
    if nd[0] == "u": yield from nds(nd[2], p + (2,))
    elif nd[0] == "b":
        yield from nds(nd[2], p + (2,)); yield from nds(nd[3], p + (3,))


def rp(nd, path, new):
    if not path: return new
    i, r = path[0], path[1:]; l = list(nd); l[i] = rp(nd[i], r, new); return tuple(l)


def gc(nd, o=None):
    o = [] if o is None else o
    for _, n in nds(nd):
        if n[0] == "c": o.append(n[1])
    return o


def stc(nd, v, k=None):
    k = [0] if k is None else k
    if nd[0] == "c":
        x = v[k[0]]; k[0] += 1; return ("c", float(x))
    if nd[0] == "u": return ("u", nd[1], stc(nd[2], v, k))
    if nd[0] == "b": return ("b", nd[1], stc(nd[2], v, k), stc(nd[3], v, k))
    return nd


def rtree(rng, nv, d=0, md=4, pl=.25):
    if d >= md or (d > 0 and rng.random() < pl):
        return ("v", int(rng.integers(nv))) if rng.random() < .65 \
            else ("c", float(np.round(rng.uniform(-2.5, 2.5), 3)))
    if rng.random() < .35:
        return ("u", str(rng.choice(list(UNA))), rtree(rng, nv, d + 1, md, pl))
    return ("b", str(rng.choice(list(BIN))), rtree(rng, nv, d + 1, md, pl), rtree(rng, nv, d + 1, md, pl))


class Chk:
    def __init__(self, X, cons, nm, n=400, h=.02, seed=0):
        rng = np.random.default_rng(seed)
        self.G = X[rng.choice(X.shape[0], min(n, X.shape[0]), replace=False)].copy()
        self.c = [(nm.index(v), s) for v, s in cons]
        self.h = np.maximum(h * (X.max(0) - X.min(0)), 1e-6)

    def viol(self, nd):
        w = 0.
        for j, s in self.c:
            Gp, Gm = self.G.copy(), self.G.copy()
            Gp[:, j] += self.h[j]; Gm[:, j] -= self.h[j]
            d = (ev(nd, Gp) - ev(nd, Gm)) / (2 * self.h[j])
            if not np.all(np.isfinite(d)): return 1.
            w = max(w, float(((d * s) < -1e-8).mean()))
        return w


def _sc(p, y, ym):
    # Least-squares scaling fc = a*f + b with a >= 0, computed without BLAS.
    if not np.all(np.isfinite(p)): return None
    pm = _mean(p); dp = p - pm
    v = _mean(dp * dp)
    if v < 1e-12: return None
    a = _mean(dp * (y - ym)) / v
    return None if a < 0 else (a, ym - a * pm)


def mse_of(nd, X, y, ym):
    p = ev(nd, X); ab = _sc(p, y, ym)
    if ab is None: return np.inf, (1., 0.)
    a, b = ab; r = a * p + b - y
    return _q(_mean(r * r)), (a, b)


def fitf(nd, X, y, ym, ck, pa=.0015, mc=45):
    c = cxty(nd)
    if c > mc: return np.inf, None
    if ck is not None and ck.viol(nd) > 0: return np.inf, None
    m, ab = mse_of(nd, X, y, ym)
    if not np.isfinite(m): return np.inf, None
    return _q(m * (1 + pa * c)), (m, c, ab)


def _nelder_mead(fun, x0, maxiter=200, xatol=1e-4, fatol=1e-6):
    # Nelder-Mead with coefficients 1, 2, 0.5, 0.5 and the SciPy default initial simplex.
    # Vertices are ordered by (value, index) so that ties are broken the same way.
    x0 = np.asarray(x0, float); N = x0.size
    sim = [x0.copy()]
    for k in range(N):
        v = x0.copy(); v[k] = 1.05 * v[k] if v[k] != 0 else 0.00025; sim.append(v)
    fs = [fun(v) for v in sim]
    for _ in range(maxiter):
        order = sorted(range(N + 1), key=lambda i: (fs[i], i))
        sim = [sim[i] for i in order]; fs = [fs[i] for i in order]
        if max(float(np.max(np.abs(v - sim[0]))) for v in sim[1:]) <= xatol and \
           max(abs(f - fs[0]) for f in fs[1:]) <= fatol:
            break
        xbar = np.array([fsum(c) for c in zip(*sim[:-1])]) / N
        xr = 2 * xbar - sim[-1]; fr = fun(xr)
        if fr < fs[0]:
            xe = 3 * xbar - 2 * sim[-1]; fe = fun(xe)
            sim[-1], fs[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < fs[-2]:
            sim[-1], fs[-1] = xr, fr
        else:
            if fr < fs[-1]:
                xc = 1.5 * xbar - 0.5 * sim[-1]; fc = fun(xc)
                if fc <= fr: sim[-1], fs[-1] = xc, fc; continue
            else:
                xcc = 0.5 * xbar + 0.5 * sim[-1]; fcc = fun(xcc)
                if fcc < fs[-1]: sim[-1], fs[-1] = xcc, fcc; continue
            for j in range(1, N + 1):
                sim[j] = sim[0] + 0.5 * (sim[j] - sim[0]); fs[j] = fun(sim[j])
    order = sorted(range(N + 1), key=lambda i: (fs[i], i))
    return sim[order[0]]


def tune(nd, X, y, ym, ck, it=200):
    c0 = gc(nd)
    if not c0 or len(c0) > 8: return nd
    def o(v):
        cd = stc(nd, v)
        if ck is not None and ck.viol(cd) > 0: return 1e12
        return mse_of(cd, X, y, ym)[0]
    cd = stc(nd, _nelder_mead(o, c0, maxiter=it))
    if ck is not None and ck.viol(cd) > 0: return nd
    return cd if mse_of(cd, X, y, ym)[0] < mse_of(nd, X, y, ym)[0] else nd


def evolve(X, y, nm, cons, pop=600, ngen=45, tn=6, seed=0, pa=.0015, mc=45, vb=False, tag=""):
    rng = np.random.default_rng(seed); nv = X.shape[1]; ym = _mean(y)
    ck = Chk(X, cons, nm, seed=seed) if cons else None
    P, g = [], 0
    while len(P) < pop and g < pop * 400:
        t = rtree(rng, nv, md=int(rng.integers(2, 5)))
        f, i = fitf(t, X, y, ym, ck, pa, mc)
        if np.isfinite(f): P.append((f, t, i))
        g += 1
    screen = len(P) / max(g, 1)
    par = {}
    def rec(t, i):
        if i is None: return
        m, c, _ = i
        if c not in par or m < par[c][0]: par[c] = (m, t)
    for f, t, i in P: rec(t, i)
    def sel(): return min([P[k] for k in rng.integers(0, len(P), tn)], key=lambda z: z[0])[1]
    for gg in range(ngen):
        NP = sorted(P, key=lambda z: z[0])[:max(2, pop // 20)]; tr = 0
        while len(NP) < pop and tr < pop * 60:
            tr += 1; r = rng.random()
            if r < .55:
                a, b = sel(), sel()
                pa_ = [p for p, _ in nds(a)]; pb = [(p, n) for p, n in nds(b)]
                ch = rp(a, pa_[int(rng.integers(len(pa_)))], pb[int(rng.integers(len(pb)))][1])
            elif r < .85:
                a = sel(); pa_ = [p for p, _ in nds(a)]
                ch = rp(a, pa_[int(rng.integers(len(pa_)))], rtree(rng, nv, md=2))
            else:
                a = sel(); cs = [(p, n) for p, n in nds(a) if n[0] == "c"]
                if not cs: ch = rtree(rng, nv, md=3)
                else:
                    p1, n1 = cs[int(rng.integers(len(cs)))]
                    ch = rp(a, p1, ("c", float(n1[1] + rng.normal(0, .35))))
            f, i = fitf(ch, X, y, ym, ck, pa, mc)
            if np.isfinite(f): NP.append((f, ch, i)); rec(ch, i)
        P = NP
        if vb and ((gg + 1) % 15 == 0 or gg == ngen - 1):
            print(f"      {tag} gen {gg+1}/{ngen}  MSE={min(P, key=lambda z: z[0])[2][0]:.4f}", flush=True)
    tu = {}
    for c in sorted(par):
        m, t = par[c]
        t2 = tune(t, X, y, ym, ck); m2, ab = mse_of(t2, X, y, ym); tu[c] = (m2, t2, ab)
    front = []
    for c in sorted(tu):
        m, t, ab = tu[c]
        if all(m < mm for cc, (mm, _, _) in tu.items() if cc < c):
            front.append(dict(complexity=c, mse=m, tree=t, scale=ab))
    return front, screen


def dcsr_pred(e, X):
    a, b = e["scale"]; return a * ev(e["tree"], X) + b


# ==============================================================================
# 3  Metrics stored with each archived front
# ==============================================================================
def r2(p, y): return float(1 - np.mean((p - y) ** 2) / np.var(y))
def rmse(p, y): return float(np.sqrt(np.mean((p - y) ** 2)))
def mae(p, y): return float(np.mean(np.abs(p - y)))
def a20(p, y): return float(np.mean(np.abs(p - y) / np.maximum(np.abs(y), 1e-9) <= .20))


def mvr(pred, X, nm, cons, n=800, h=.02, seed=0):
    rng = np.random.default_rng(seed)
    G = X[rng.choice(X.shape[0], min(n, X.shape[0]), replace=False)].copy()
    hh = np.maximum(h * (X.max(0) - X.min(0)), 1e-6); d_, w = {}, 0.
    for v, s in cons:
        j = nm.index(v); Gp, Gm = G.copy(), G.copy()
        Gp[:, j] += hh[j]; Gm[:, j] -= hh[j]
        d = (pred(Gp) - pred(Gm)) / (2 * hh[j]); d = np.where(np.isfinite(d), d, 0.)
        rt = float(((d * s) < -1e-8).mean()); d_[v] = rt; w = max(w, rt)
    return d_, w


def drawdown(pred, X, nm, tn="t", nmix=200, nt=60, seed=0, t_range=None):
    rng = np.random.default_rng(seed); j = nm.index(tn)
    B = X[rng.choice(X.shape[0], min(nmix, X.shape[0]), replace=False)]
    lo, hi = t_range if t_range else (1 / 28, 365 / 28)
    ts = np.linspace(lo, hi, nt); w = 0.
    for row in B:
        Mx = np.tile(row, (nt, 1)); Mx[:, j] = ts; f = pred(Mx)
        if np.all(np.isfinite(f)): w = max(w, float(np.max(np.maximum.accumulate(f) - f)))
    return w


def convex(pred, X, nm, tn="t", nmix=150, nt=80, seed=0, t_range=None):
    rng = np.random.default_rng(seed); j = nm.index(tn)
    B = X[rng.choice(X.shape[0], min(nmix, X.shape[0]), replace=False)]
    lo, hi = t_range if t_range else (1., 365 / 28)
    ts = np.linspace(lo, hi, nt); dt = ts[1] - ts[0]; bad = tot = 0
    for row in B:
        Mx = np.tile(row, (nt, 1)); Mx[:, j] = ts; f = pred(Mx)
        if np.all(np.isfinite(f)):
            d2 = f[2:] - 2 * f[1:-1] + f[:-2]
            bad += int((d2 / dt ** 2 > 1e-6).sum()); tot += len(d2)
    return bad / max(tot, 1)


def abrams(pred, X, nm, wb="wc", n=600, seed=0):
    rng = np.random.default_rng(seed)
    G = X[rng.choice(X.shape[0], min(n, X.shape[0]), replace=False)]
    j = nm.index(wb); f = pred(G); ok = np.isfinite(f) & (f > .5)
    return np.nan if ok.sum() < 30 else float(np.polyfit(G[ok, j], np.log(f[ok]), 1)[0])


# ==============================================================================
# 4  Archives
# ==============================================================================
def tree_to_json(nd):
    t = nd[0]
    if t == "c": return ["c", float(nd[1])]
    if t == "v": return ["v", int(nd[1])]
    if t == "u": return ["u", nd[1], tree_to_json(nd[2])]
    return ["b", nd[1], tree_to_json(nd[2]), tree_to_json(nd[3])]


def tree_from_json(j):
    t = j[0]
    if t == "c": return ("c", float(j[1]))
    if t == "v": return ("v", int(j[1]))
    if t == "u": return ("u", j[1], tree_from_json(j[2]))
    return ("b", j[1], tree_from_json(j[2]), tree_from_json(j[3]))


def save_run(kind, model, seed, fr, sel, screen, metrics, Xte, yte, nm):
    rec = dict(kind=kind, model=model, seed=seed, selected_complexity=int(sel["complexity"]),
               init_acceptance=screen, metrics=metrics,
               front=[dict(complexity=int(e["complexity"]), train_mse=float(e["mse"]),
                           test_r2=r2(dcsr_pred(e, Xte), yte), a=float(e["scale"][0]),
                           b=float(e["scale"][1]), expr=sx(e["tree"], nm), expr_full=sx_full(e["tree"], nm),
                           tree=tree_to_json(e["tree"])) for e in fr])
    with open(os.path.join(RUN_DIR, f"{kind}_{model}_{seed}.json"), "w", encoding="utf-8") as fh:
        json.dump(rec, fh, ensure_ascii=False)


def split(n, sd):
    idx = np.random.default_rng(sd).permutation(n)
    ntr, nva = int(.7 * n), int(.2 * n)
    return idx[:ntr], idx[ntr:ntr + nva], idx[ntr + nva:]


# ==============================================================================
# 5  Searches
# ==============================================================================
def run_main(X, y, nm):
    n = len(y)
    for sd in SEEDS:
        tr, va, te = split(n, sd)
        for model, cons in (("DCSR", MONOTONE), ("SR-uncon", [])):
            t0 = time.time()
            fr, sc = evolve(X[tr], y[tr], nm, cons, GP_POP, GP_GEN, seed=sd)
            be = max(fr, key=lambda e: -e["mse"])
            f = lambda Z, e=be: dcsr_pred(e, Z)
            d_, w = mvr(f, X[te], nm, MONOTONE)
            m = dict(R2_train=r2(f(X[tr]), y[tr]), R2_val=r2(f(X[va]), y[va]), R2_test=r2(f(X[te]), y[te]),
                     RMSE_train=rmse(f(X[tr]), y[tr]), RMSE_test=rmse(f(X[te]), y[te]),
                     MAE_test=mae(f(X[te]), y[te]), A20_test=a20(f(X[te]), y[te]),
                     MVR=w, MVR_wc=d_["wc"], MVR_t=d_["t"], Drawdown=drawdown(f, X[te], nm),
                     Convexity=convex(f, X[te], nm), AbramsSlope=abrams(f, X[te], nm),
                     Complexity=int(be["complexity"]), InitRejection=1 - sc)
            save_run("main", model, sd, fr, be, sc, m, X[te], y[te], nm)
            print(f"  seed {sd:<5d} {model:<8s} R2_test {m['R2_test']:.4f}  MVR {100*w:.2f}%  C={be['complexity']}  "
                  f"rejected {100*(1-sc):.1f}%  ({time.time()-t0:.0f} s)", flush=True)


def run_ablation(X, y, nm, raw):
    rawX = raw[RAW_NAMES].values; n = len(y)
    CFG = {"V0": (False, False), "V1": (True, False), "V2": (False, True), "V3": (True, True)}
    for sd in SEEDS:
        idx = np.random.default_rng(sd).permutation(n)
        tr_, te_ = idx[:int(.7 * n)], idx[int(.9 * n):]
        for vn, (use_pi, use_mono) in CFG.items():
            Xs, nmv = (X, nm) if use_pi else (rawX, RAW_NAMES)
            ev_cons = MONOTONE if use_pi else RAW_MONO
            fr_, sc = evolve(Xs[tr_], y[tr_], nmv, ev_cons if use_mono else [], GP_POP_AB, GP_GEN_AB, seed=sd)
            be_ = max(fr_, key=lambda e: -e["mse"])
            f = lambda Z, e=be_: dcsr_pred(e, Z)
            adm = sum(mvr(lambda Z, ee=e_: dcsr_pred(ee, Z), Xs[te_], nmv, ev_cons)[1] == 0 for e_ in fr_)
            _, w = mvr(f, Xs[te_], nmv, ev_cons)
            m = dict(R2_test=r2(f(Xs[te_]), y[te_]), RMSE_test=rmse(f(Xs[te_]), y[te_]), MVR=w,
                     Drawdown=drawdown(f, Xs[te_], nmv, tn="t" if use_pi else "Age",
                                       t_range=None if use_pi else (1.0, 365.0)),
                     Complexity=int(be_["complexity"]), FrontSize=len(fr_), FrontAdmissible=adm / max(len(fr_), 1))
            save_run("ablation", vn, sd, fr_, be_, sc, m, Xs[te_], y[te_], nmv)
            print(f"  seed {sd:<5d} {vn}  R2 {m['R2_test']:.4f}  MVR {100*w:.2f}%  admissible {100*m['FrontAdmissible']:.1f}%",
                  flush=True)


def main():
    t0 = time.time()
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}", flush=True)
    raw = load_data(DATA_PATH); Xdf, y = build_pi(raw); X = Xdf.values; nm = list(Xdf.columns)
    print("DCSR and SR-uncon"); run_main(X, y, nm)
    print("Ablation V0-V3"); run_ablation(X, y, nm, raw)
    print(f"finished in {(time.time() - t0) / 60:.1f} min, output in {OUT_DIR}")


if __name__ == "__main__":
    main()
