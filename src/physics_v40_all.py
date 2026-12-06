# -*- coding: utf-8 -*-
"""Shared code (version 4.0): data loading, dimensionless groups, data splits,
the GP engine, PGL, the baseline models and the plotting routines for
Figs. 2, 4, 6 and S1-S4."""
import os
import time
import warnings
from math import fsum

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import pearsonr
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

import study_paths

warnings.filterwarnings("ignore")

UCI_PATH = str(study_paths.UCI)
EXT_PATH = str(study_paths.GX)
FIG_DIR = str(study_paths.BUILD / "figures")
SEEDS = [42, 0, 1, 7, 2024]
SEEDS30 = list(range(100, 130))
FIG_FORMATS = tuple(os.environ.get("PC_FMT", "png,pdf,tiff").split(","))
PNG_DPI, TIFF_DPI = 600, 1000
GP_POP, GP_GEN = 600, 45


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------------------
# 1  Data and dimensionless groups
# ------------------------------------------------------------------------------
T_REF, EPS = 28.0, 1e-9
PI_NAMES = ["wc", "scm_r", "slag_f", "sp_r", "ab", "sand", "t"]
RAW_NAMES = ["wc", "BFS", "FA", "SP", "CA", "FIA", "Age"]
MONOTONE = [("wc", -1), ("t", +1)]
RAW_MONO = [("wc", -1), ("Age", +1)]
MONO_CST = [-1, 0, 0, 0, 0, 0, 1]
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
    res = pd.DataFrame({k: df[v].astype(float).values for k, v in out.items()})
    for extra in ("cement", "water"):
        col = next((nm[k] for k in nm if k == extra), None)
        if col is not None: res[extra.capitalize()] = df[col].astype(float).values
    return res


def build_pi(df, sp_ref=400., ab_ref=1000., t_ref=T_REF, alt_ratios=False):
    wc = df["wc"].values
    BFS, FA, SP = df["BFS"].values, df["FA"].values, df["SP"].values
    CA, FIA, A = df["CA"].values, df["FIA"].values, df["Age"].values
    scm = BFS + FA
    if alt_ratios:
        cols = {"wc": wc, "scm_r": scm / (scm + CA + FIA + EPS), "slag_f": BFS / (scm + EPS),
                "sp_r": 100 * SP / (CA + FIA + EPS), "ab": CA / (FIA + EPS), "sand": FIA / (CA + FIA + EPS), "t": A / t_ref}
    else:
        cols = {"wc": wc, "scm_r": scm / (scm + CA + EPS), "slag_f": BFS / (scm + EPS), "sp_r": SP / sp_ref,
                "ab": (CA + FIA) / ab_ref - scm / sp_ref, "sand": FIA / (CA + FIA + EPS), "t": A / t_ref}
    return pd.DataFrame(cols)[PI_NAMES], df["fc"].values


def split(n, sd):
    idx = np.random.default_rng(sd).permutation(n)
    ntr, nva = int(.7 * n), int(.2 * n)
    return idx[:ntr], idx[ntr:ntr + nva], idx[ntr + nva:]


def mix_keys(df):
    # w/c and the contents of BFS, FA, SP, CA and FIA identify a mix. The Guangxi table also
    # holds C and W, which enter its keys and give the same 719 mixes.
    cols =[c for c in ("Cement", "Water") if c in df.columns] + ["wc", "BFS", "FA", "SP", "CA", "FIA"]
    return df[cols].round(3).astype(str).agg("|".join, axis=1).values


def grouped_split(df, sd):
    # Exact duplicates are dropped. All ages of one mix (proportions rounded to 0.001)
    # stay together. Mixes are listed in order of first appearance, shuffled with
    # default_rng(sd) and assigned by cumulative record count (<= 70 %, <= 90 %, rest).
    keep = ~df.duplicated(keep="first").values
    idx_all = np.where(keep)[0]
    keys = mix_keys(df.iloc[idx_all])
    groups = pd.unique(keys)
    cnt = pd.Series(keys).value_counts()
    order = groups[np.random.default_rng(sd).permutation(len(groups))]
    lab, c, N = {}, 0, len(keys)
    for k in order:
        c += cnt[k]; lab[k] = 0 if c <= .7 * N else (1 if c <= .9 * N else 2)
    L = np.array([lab[k] for k in keys])
    return idx_all[L == 0], idx_all[L == 1], idx_all[L == 2], len(groups), int((~keep).sum())


# ------------------------------------------------------------------------------
# 2  GP engine (as in v3.9: math.fsum sums, fitness compared at 9 significant
#    digits, built-in Nelder-Mead for the constants)
# ------------------------------------------------------------------------------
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
SIG = 9


def _q(v): return float(f"{v:.{SIG}g}") if np.isfinite(v) else v
def _mean(a): return fsum(np.asarray(a, float).ravel().tolist()) / a.size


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


def evolve(X, y, nm, cons, pop=600, ngen=45, tn=6, seed=0, pa=.0015, mc=45):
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


def gp_pred(e, X):
    a, b = e["scale"]; return a * ev(e["tree"], X) + b


# ------------------------------------------------------------------------------
# 3  Accuracy metrics and PCC-1 with plain central differences (Table S14)
# ------------------------------------------------------------------------------
def r2(p, y): return float(1 - np.mean((p - y) ** 2) / np.var(y))
def rmse(p, y): return float(np.sqrt(np.mean((p - y) ** 2)))
def mae(p, y): return float(np.mean(np.abs(p - y)))
def a20(p, y): return float(np.mean(np.abs(p - y) / np.maximum(np.abs(y), 1e-9) <= .20))


def _dirs(pred, X, nm, cons, hh):
    out = {}
    for v, s in cons:
        j = nm.index(v); Gp, Gm = X.copy(), X.copy()
        Gp[:, j] += hh[j]; Gm[:, j] -= hh[j]
        d = (pred(Gp) - pred(Gm)) / (2 * hh[j]); d = np.where(np.isfinite(d), d, 0.)
        out[v] = (d * s) < -1e-8
    return out


def mvr(pred, X, nm, cons, h=.02, hh=None):
    # Central differences without the lower age bound. Returns the directional
    # rates, their maximum and the share of records that break either law.
    X = np.asarray(X, float)
    if hh is None: hh = np.maximum(h * (X.max(0) - X.min(0)), 1e-6)
    v = _dirs(pred, X, nm, cons, hh)
    rates = {k: float(b.mean()) for k, b in v.items()}
    either = float(np.logical_or.reduce(list(v.values())).mean())
    return rates, max(rates.values()), either


# ------------------------------------------------------------------------------
# 4  Models
# ------------------------------------------------------------------------------
def pgl_basis(Z, k=0.9, age="hyp"):
    Z = np.asarray(Z, float); t = np.maximum(Z[:, 6], 1e-9)
    ga = t / (k + t) if age == "hyp" else np.log(t)
    return np.c_[ga, 1 / np.maximum(Z[:, 0], 1e-9), Z[:, 2], Z[:, 3], Z[:, 1], Z[:, 4], Z[:, 5]]


PGL_TERMS = ["g(τ)", "1/(w/c)", "Πslag", "Πsp", "Πscm", "Πab", "Πsand", "Intercept"]


class PGL:
    # Linear in the coefficients. The coefficients of g(tau) and 1/(w/c) are bounded
    # below by zero (L-BFGS-B started from the OLS solution).
    def __init__(self, k=0.9, age="hyp", signs=True):
        self.k, self.age, self.signs = k, age, signs

    def fit(self, X, y):
        F = pgl_basis(X, self.k, self.age); A = np.c_[F, np.ones(len(F))]
        b0 = np.linalg.lstsq(A, y, rcond=None)[0]
        if self.signs:
            b0[:2] = np.maximum(b0[:2], 0.)
            b0 = minimize(lambda b: float(((A @ b - y) ** 2).sum()), b0, jac=lambda b: 2. * (A.T @ (A @ b - y)),
                          bounds=[(0, None), (0, None)] + [(None, None)] * 6, method="L-BFGS-B",
                          options=dict(maxiter=900)).x
        self.coef_ = b0; return self

    def predict(self, X):
        return pgl_basis(X, self.k, self.age) @ self.coef_[:-1] + self.coef_[-1]


def make_model(name, seed=42):
    if name == "PGL": return PGL()
    if name == "PGL-lntau": return PGL(age="log")
    if name == "PGL-nosign": return PGL(signs=False)
    if name == "RF": return RandomForestRegressor(n_estimators=300, random_state=seed, n_jobs=-1)
    if name == "RF-mono": return RandomForestRegressor(n_estimators=300, random_state=seed, n_jobs=-1, monotonic_cst=MONO_CST)
    if name == "GB": return GradientBoostingRegressor(n_estimators=400, max_depth=4, learning_rate=.06, random_state=seed)
    if name in ("HGB", "HGB-mono"):
        return HistGradientBoostingRegressor(max_iter=400, learning_rate=.06, max_depth=4, max_leaf_nodes=None,
                                             min_samples_leaf=1, l2_regularization=0., early_stopping=False,
                                             random_state=seed, monotonic_cst=MONO_CST if name == "HGB-mono" else None)
    if name == "SVR": return make_pipeline(StandardScaler(), SVR(C=100, gamma=.1, epsilon=.1))
    if name == "MLP": return make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=3000,
                                                                         early_stopping=False, n_iter_no_change=12, random_state=seed))
    if name == "MLP-light": return make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=600,
                                                                               early_stopping=True, validation_fraction=.1,
                                                                               n_iter_no_change=12, random_state=seed))
    raise ValueError(name)


def fit_predict(name, Xtr, ytr, seed):
    m = make_model(name, seed).fit(Xtr, ytr); return m, m.predict


# ------------------------------------------------------------------------------
# 5  GP archives
# ------------------------------------------------------------------------------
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


def run_pred(rec, complexity=None):
    c = rec["selected_complexity"] if complexity is None else complexity
    e = next(e for e in rec["front"] if e["complexity"] == c); t = tree_from_json(e["tree"])
    return lambda Z: e["a"] * ev(t, np.asarray(Z, float)) + e["b"]


MAIN7 = ["PGL", "DCSR", "SR-uncon", "RF", "GB", "SVR", "MLP"]
ENS3 = ["RF-mono", "HGB", "HGB-mono"]


def _fixed_hh():
    hh = np.full(7, 1e-6); hh[0] = .01; hh[6] = 1 / 28.; return hh


# ------------------------------------------------------------------------------
# 6  Figures
# ------------------------------------------------------------------------------
rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                 "mathtext.fontset": "stix", "font.size": 14, "axes.titlesize": 14, "axes.labelsize": 14,
                 "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 14, "legend.title_fontsize": 14,
                 "figure.titlesize": 14, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
                 "ytick.right": True, "axes.linewidth": 1.0, "axes.unicode_minus": True, "savefig.bbox": "tight",
                 "savefig.pad_inches": .05, "pdf.fonttype": 42, "ps.fonttype": 42, "legend.frameon": True})
FS = 14
CLR = {"PGL": "#1B4F72", "DCSR": "#2E86AB", "SR-uncon": "#5D8AA8", "RF": "#A93226", "GB": "#D68910", "SVR": "#6C3483",
       "MLP": "#148F77", "RF-mono": "#E6B0AA", "HGB": "#F5CBA7", "HGB-mono": "#B9770E"}
MK = {"PGL": "o", "DCSR": "D", "SR-uncon": "s", "RF": "^", "GB": "v", "SVR": "P", "MLP": "X", "RF-mono": "<", "HGB": ">", "HGB-mono": "h"}
LS = {"wc": r"$w/c$", "scm_r": r"$\Pi_{\mathrm{scm}}$", "slag_f": r"$\Pi_{\mathrm{slag}}$", "sp_r": r"$\Pi_{\mathrm{sp}}$",
      "ab": r"$\Pi_{\mathrm{ab}}$", "sand": r"$\Pi_{\mathrm{sand}}$", "t": r"$\tau$"}
FC = r"$f_\mathrm{c}$"


def savefig(fig, name):
    for ext in FIG_FORMATS:
        p = os.path.join(FIG_DIR, f"{name}.{ext}")
        if ext == "png": fig.savefig(p, dpi=PNG_DPI)
        elif ext == "tiff": fig.savefig(p, dpi=TIFF_DPI, pil_kwargs={"compression": "tiff_lzw"})
        else: fig.savefig(p)
    plt.close(fig); log("saved", name)


def plab(ax, L, dx=-.13, dy=1.03):
    ax.text(dx, dy, f"({L})", transform=ax.transAxes, fontsize=FS, fontweight="bold", va="bottom", ha="left")


def trend_bins(x, y, nb=12, minn=8):
    # Up to 12 quantile bins. Values are rounded to 6 decimals so that 1 - 1e-9 in
    # Pi_slag falls in the same bin as 1, tied edges are merged and bins with fewer
    # than 8 records are skipped. Each bin is plotted at its midpoint and mean fc.
    xr = np.round(np.asarray(x, float), 6)
    edges = np.unique(np.quantile(xr, np.linspace(0, 1, nb + 1)))
    b = np.clip(np.searchsorted(edges, xr, side="right") - 1, 0, len(edges) - 2)
    xs, ys = [], []
    for k in range(len(edges) - 1):
        m_ = b == k
        if m_.sum() >= minn: xs.append((edges[k] + edges[k + 1]) / 2); ys.append(float(y[m_].mean()))
    return np.array(xs), np.array(ys)


def fig2(D):
    from scipy.interpolate import PchipInterpolator
    X, y = D["X"], D["y"]
    fig, axs = plt.subplots(2, 4, figsize=(18, 8.6)); axs = axs.ravel(); info = []
    for k, nm_ in enumerate(PI_NAMES):
        ax = axs[k]; x = X[:, k]; o = np.argsort(y)
        ax.scatter(x[o], y[o], c=y[o], cmap="YlGnBu", s=10, alpha=.85, edgecolors="none", vmin=0, vmax=85)
        bx, by = trend_bins(x, y)
        if len(bx) >= 2:
            xx = np.linspace(bx.min(), bx.max(), 200)
            ax.plot(xx, PchipInterpolator(bx, by)(xx), color="#A93226", lw=2.4, zorder=4)
            ax.plot(bx, by, "o", ms=5, color="#A93226", mec="white", mew=.8, zorder=5)
        rr = pearsonr(x, y)[0]
        ax.text(.96, .95, f"$r$ = {rr:+.2f}".replace("+-", "−").replace("-", "−"), transform=ax.transAxes, ha="right", va="top",
                bbox=dict(fc="white", ec="0.6", alpha=.9, boxstyle="round,pad=0.25"))
        ax.set_xlabel(LS[nm_]); ax.set_ylim(-2, 88)
        if k % 4 == 0: ax.set_ylabel(f"{FC} (MPa)")
        plab(ax, chr(97 + k), dx=-.2 if k % 4 == 0 else -.12)
        info.append(dict(Group=nm_, r=rr, Bin_x=np.round(bx, 3).tolist(), Bin_fc=np.round(by, 1).tolist()))
    axs[7].axis("off"); fig.tight_layout()
    savefig(fig, "Fig. 2 Compressive strength against the seven dimensionless groups")
    pd.DataFrame(info).to_excel(os.path.join(FIG_DIR, "Fig. 2 data Trend-line bin means.xlsx"), index=False)


def tex(nd, nm):
    LT = {"wc": r"(w/c)", "scm_r": r"\Pi_{\mathrm{scm}}", "slag_f": r"\Pi_{\mathrm{slag}}", "sp_r": r"\Pi_{\mathrm{sp}}",
          "ab": r"\Pi_{\mathrm{ab}}", "sand": r"\Pi_{\mathrm{sand}}", "t": r"\tau"}
    t = nd[0]
    if t == "c": return f"{nd[1]:.3f}".rstrip("0").rstrip(".")
    if t == "v": return LT[nm[nd[1]]]
    if t == "u":
        op, inner = nd[1], tex(nd[2], nm)
        return {"neg": "-" + (inner if nd[2][0] in ("v", "c") else r"\left(%s\right)" % inner), "sqrt": r"\sqrt{%s}" % inner,
                "log": r"\ln\left(%s\right)" % inner, "exp": r"\exp\left(%s\right)" % inner, "inv": r"\frac{1}{%s}" % inner,
                "sq": r"\left(%s\right)^{2}" % inner}[op]
    op = nd[1]
    if op == "div": return r"\frac{%s}{%s}" % (tex(nd[2], nm), tex(nd[3], nm))
    a_, b_ = tex(nd[2], nm), tex(nd[3], nm)
    if op in ("add", "sub") and _is_negc(nd[3]):
        return (r"%s - %s" if op == "add" else r"%s + %s") % (a_, tex(("c", abs(nd[3][1])), nm))
    if op == "sub" and nd[3][0] == "b" and nd[3][1] in ("add", "sub"): b_ = r"\left(%s\right)" % b_
    return {"add": r"%s + %s", "sub": r"%s - %s", "mul": r"%s \cdot %s"}[op] % (a_, b_)


def fig4(D, R):
    M = R["main"]; fr = R["runs"][("main", "DCSR", 42)]["front"]
    pgl42 = float(M[(M.Model == "PGL") & (M.Seed == 42)].R2_test.iloc[0])
    cc = [e["complexity"] for e in fr]; rr = [e["test_r2"] for e in fr]
    byc = {e["complexity"]: e for e in fr}; kc = 12 if 12 in byc else max(cc)
    fig = plt.figure(figsize=(16, 6.4)); gs = GridSpec(1, 2, width_ratios=[1, .9], wspace=.12)
    ax = fig.add_subplot(gs[0])
    ax.plot(cc, rr, "-o", color=CLR["DCSR"], ms=6, lw=2, mec="white", mew=.8, label="DCSR Pareto front (seed 42)", zorder=3)
    ax.axhline(pgl42, color=CLR["PGL"], ls="--", lw=2, label=f"PGL, same split ($R^2$ = {pgl42:.3f})")
    ax.scatter([kc], [byc[kc]["test_r2"]], s=230, facecolors="none", edgecolors=CLR["RF"], lw=2.3, zorder=5)
    ax.annotate(f"$C$ = {kc},  $R^2$ = {byc[kc]['test_r2']:.3f}", (kc, byc[kc]["test_r2"]), xytext=(30, -70),
                textcoords="offset points", color=CLR["RF"], arrowprops=dict(arrowstyle="->", color=CLR["RF"], lw=1.5))
    ax.set_xlabel("Expression complexity $C$"); ax.set_ylabel(r"Test-set $R^2$"); ax.set_ylim(0, 1.0)
    ax.grid(alpha=.28); ax.legend(loc="lower right"); plab(ax, "a", -.11)
    ax2 = fig.add_subplot(gs[1]); ax2.axis("off")
    ax2.text(0, 1.0, "Representative expressions on the front", fontweight="bold", va="top")
    for i, c in enumerate([c for c in (2, 9, 12) if c in byc]):
        e = byc[c]
        ax2.text(0, .84 - i * .31, f"$C$ = {c},  $R^2$ = {e['test_r2']:.3f}", va="top", color=CLR["PGL"], fontweight="bold")
        ax2.text(.03, .74 - i * .31, "$" + tex(tree_from_json(e["tree"]), PI_NAMES) + "$", va="top", fontsize=FS + 2)
    plab(ax2, "b", -.02, 1.03)
    savefig(fig, "Fig. 4 Accuracy-complexity Pareto front of DCSR for seed 42")


def fig6(D, fitted):
    X, y = D["X"], D["y"]; F, tr, va, te = fitted; rows = []
    fig = plt.figure(figsize=(21, 11.5)); outer = GridSpec(2, 4, figure=fig, hspace=.42, wspace=.38)
    for k, m in enumerate(MAIN7):
        r_, c_ = divmod(k, 4)
        g2 = outer[r_, c_].subgridspec(2, 2, width_ratios=[4, 1], height_ratios=[1, 4], hspace=.04, wspace=.04)
        axs = fig.add_subplot(g2[1, 0]); axt = fig.add_subplot(g2[0, 0], sharex=axs); axr = fig.add_subplot(g2[1, 1], sharey=axs)
        ptr, pte = F[m](X[tr]), F[m](X[te]); lim = [0, max(y.max(), pte.max()) * 1.06]
        axs.fill_between(lim, [l * .8 for l in lim], [l * 1.2 for l in lim], color=CLR["DCSR"], alpha=.10, lw=0)
        axs.fill_between(lim, [l * .9 for l in lim], [l * 1.1 for l in lim], color=CLR["DCSR"], alpha=.16, lw=0)
        axs.plot(lim, lim, "-", color="0.25", lw=1.3, zorder=2)
        axs.scatter(y[tr], ptr, s=12, c="0.72", alpha=.45, edgecolors="none", zorder=1)
        axs.scatter(y[te], pte, s=30, c=CLR[m], alpha=.85, edgecolors="white", linewidths=.5, zorder=3)
        sl, ic = np.polyfit(y[te], pte, 1)
        axs.plot(lim, [sl * v + ic for v in lim], "--", color=CLR["RF"], lw=1.7, zorder=4)
        axs.set_xlim(lim); axs.set_ylim(lim); axs.set_xlabel(f"Measured {FC} (MPa)"); axs.set_ylabel(f"Predicted {FC} (MPa)")
        axs.text(.04, .97, f"$R^2_{{\\mathrm{{tr}}}}$ = {r2(ptr, y[tr]):.3f}\n$R^2_{{\\mathrm{{te}}}}$ = {r2(pte, y[te]):.3f}\n"
                 f"RMSE = {rmse(pte, y[te]):.2f}\n$A_{{20}}$ = {a20(pte, y[te]):.2f}", transform=axs.transAxes, va="top",
                 bbox=dict(fc="white", ec="0.65", alpha=.92, boxstyle="round,pad=0.3"))
        axs.text(.97, .04, f"$y$ = {sl:.2f}$x$ {'+' if ic >= 0 else '−'} {abs(ic):.1f}", transform=axs.transAxes, ha="right", color=CLR["RF"])
        axs.grid(alpha=.22)
        axt.hist(y[te], bins=22, color="0.65", edgecolor="white", linewidth=.5)
        axr.hist(pte, bins=22, orientation="horizontal", color=CLR[m], alpha=.72, edgecolor="white", linewidth=.5)
        axt.tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False); axt.set_yticks([])
        axr.tick_params(axis="y", which="both", left=False, right=False, labelleft=False); axr.set_xticks([])
        for a_ in (axt, axr):
            for spn in a_.spines.values(): spn.set_visible(False)
        axt.set_title(m, pad=6)
        axs.text(-.30, 1.32, f"({chr(97 + k)})", transform=axs.transAxes, fontweight="bold", va="top")
        rows.append(dict(Model=m, Slope=sl, Intercept=ic, Crossing_MPa=ic / (1 - sl) if sl < 1 else np.nan,
                         R2_train=r2(ptr, y[tr]), R2_test=r2(pte, y[te]), RMSE_test=rmse(pte, y[te]), A20=a20(pte, y[te])))
    savefig(fig, "Fig. 6 Predicted against measured strength for seed 42")
    pd.DataFrame(rows).round(4).to_excel(os.path.join(FIG_DIR, "Fig. 6 data Regression lines for seed 42.xlsx"), index=False)


def figS1(D):
    raw = D["raw"]; V = pd.DataFrame({"w/c": raw.wc, "BFS": raw.BFS, "FA": raw.FA, "SP": raw.SP, "CA": raw.CA,
                                      "FIA": raw.FIA, "Age": raw.Age, "$f_\\mathrm{c}$": raw.fc})
    C = V.corr().values; n = C.shape[0]; Cm = np.where(np.tril(np.ones_like(C), 0) == 1, C, np.nan)
    fig, ax = plt.subplots(figsize=(9.5, 8.2)); im = ax.imshow(Cm, cmap="RdBu_r", vmin=-1, vmax=1)
    for i in range(n):
        for j in range(i + 1):
            ax.text(j, i, f"{C[i, j]:.2f}".replace("-", "−"), ha="center", va="center", color="white" if abs(C[i, j]) > .6 else "k")
    ax.set_xticks(range(n)); ax.set_yticks(range(n)); ax.set_xticklabels(V.columns, rotation=45, ha="right"); ax.set_yticklabels(V.columns)
    ax.tick_params(top=False, right=False); [s.set_visible(False) for s in ax.spines.values()]
    cb = fig.colorbar(im, ax=ax, fraction=.046, pad=.03); cb.set_label("Pearson $r$")
    fig.tight_layout(); savefig(fig, "Fig. S1 Pearson correlation matrix of the inputs and compressive strength")


def figS2_S3(D, fitted):
    X, y = D["X"], D["y"]; F, tr, va, te = fitted
    res = [F[m](X[te]) - y[te] for m in MAIN7]
    fig, ax = plt.subplots(figsize=(14, 6.2))
    vp = ax.violinplot(res, showmedians=True, showextrema=True, widths=.8)
    for b, m in zip(vp["bodies"], MAIN7): b.set_facecolor(CLR[m]); b.set_edgecolor("k"); b.set_alpha(.75)
    for k in ("cmedians", "cmins", "cmaxes", "cbars"): vp[k].set_color("0.15"); vp[k].set_linewidth(1.1)
    ax.axhline(0, ls="--", color="#A93226", lw=1.4); ax.set_xticks(range(1, 8)); ax.set_xticklabels(MAIN7)
    ax.set_ylabel("Prediction residual (MPa)"); ax.grid(alpha=.25, axis="y"); fig.tight_layout()
    savefig(fig, "Fig. S2 Residual distributions of the seven models on the seed-42 test set")
    obs_sd = np.std(y[te]); fig = plt.figure(figsize=(10, 8.6)); ax = fig.add_subplot(111, polar=True)
    ax.set_thetamin(0); ax.set_thetamax(90); smax = obs_sd * 1.35
    for rc in (.3, .5, .7, .8, .9, .95, .99):
        ax.plot([np.arccos(rc)] * 2, [0, smax], color="0.85", lw=.8)
    th = np.linspace(0, np.pi / 2, 200)
    for rms in np.arange(.25, 1.5, .25) * obs_sd:
        rr_ = np.linspace(0, smax, 300); T, Rg = np.meshgrid(th, rr_)
        Z = np.sqrt(obs_sd ** 2 + Rg ** 2 - 2 * obs_sd * Rg * np.cos(T)); ax.contour(T, Rg, Z, [rms], colors="#D68910", linewidths=.8, linestyles="--")
    ax.plot(0, obs_sd, "*", ms=18, color="k", label="Observed", zorder=6)
    for m in MAIN7:
        p = F[m](X[te]); ax.plot(np.arccos(np.corrcoef(p, y[te])[0, 1]), np.std(p), MK[m], ms=14, color=CLR[m], mec="k", label=m, zorder=5)
    ax.set_rlim(0, smax); ax.set_thetagrids(np.degrees(np.arccos([.3, .5, .7, .8, .9, .95, .99])), labels=["0.3", "0.5", "0.7", "0.8", "0.9", "0.95", "0.99"])
    ax.set_xlabel("Standard deviation (MPa)", labelpad=24); ax.text(np.radians(48), smax * 1.13, "Correlation coefficient", rotation=-42, ha="center")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0)); fig.tight_layout()
    savefig(fig, "Fig. S3 Taylor diagram of the seven models on the seed-42 test set")


def figS4(D):
    X, y = D["X"], D["y"]; tr, va, te = split(len(y), 42); pg = PGL().fit(X[tr], y[tr])
    F = pgl_basis(X[tr]); std = np.abs(pg.coef_[:-1]) * F.std(0)
    lab = [r"$g(\tau)$", r"$1/(w/c)$", r"$\Pi_{\mathrm{slag}}$", r"$\Pi_{\mathrm{sp}}$", r"$\Pi_{\mathrm{scm}}$", r"$\Pi_{\mathrm{ab}}$", r"$\Pi_{\mathrm{sand}}$"]
    fig, axs = plt.subplots(1, 3, figsize=(19, 5.6)); o = np.argsort(std)
    axs[0].barh(range(7), std[o], color=CLR["PGL"]); axs[0].set_yticks(range(7)); axs[0].set_yticklabels([lab[i] for i in o])
    axs[0].set_xlabel("Standardised |coefficient| (MPa)"); axs[0].set_title("PGL: explicit coefficients")
    rows = [dict(Model="PGL", Term=lab[i], Value=std[i]) for i in range(7)]
    for k, m in enumerate(("RF", "GB")):
        mod = make_model(m, 42).fit(X[tr], y[tr])
        pi = permutation_importance(mod, X[te], y[te], n_repeats=12, random_state=42, scoring="r2")
        o = np.argsort(pi.importances_mean)
        axs[k + 1].barh(range(7), pi.importances_mean[o], xerr=pi.importances_std[o], color=CLR[m], ecolor="0.3", capsize=3)
        axs[k + 1].set_yticks(range(7)); axs[k + 1].set_yticklabels([LS[PI_NAMES[i]] for i in o])
        axs[k + 1].set_xlabel(r"Permutation importance ($\Delta R^2$)"); axs[k + 1].set_title(f"{m}: post-hoc importance")
        rows += [dict(Model=m, Term=PI_NAMES[i], Value=pi.importances_mean[i]) for i in range(7)]
    for k, a in enumerate(axs): plab(a, chr(97 + k), -.22); a.grid(alpha=.25, axis="x")
    fig.tight_layout(); savefig(fig, "Fig. S4 Standardised PGL coefficients and permutation importance of RF and GB")
    pd.DataFrame(rows).round(4).to_excel(os.path.join(FIG_DIR, "Fig. S4 data Importance values.xlsx"), index=False)
