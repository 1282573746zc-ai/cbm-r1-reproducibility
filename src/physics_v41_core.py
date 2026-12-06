# -*- coding: utf-8 -*-
"""PCC-1 to PCC-4 with the lower age bound, PGL with the output floor, PGL-exp
(fitted to ln fc) and the dimensional audit of PCC-5 (version 4.1)."""
import ast
import hashlib
import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import physics_v40_all as pv
import study_paths

DATA_UCI = str(study_paths.UCI)
DATA_EXT = str(study_paths.GX)
V39_RUNS = str(study_paths.FRONT)
WORK_DIR = str(study_paths.BUILD)
RUN_ROOT = os.path.join(WORK_DIR, "runs")
os.makedirs(RUN_ROOT, exist_ok=True)


def sha8_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(65536)
            if not b:
                break
            h.update(b)
    return h.hexdigest()[:8]


# ------------------------------------------------------------------------------
# PCC-1 with bounded differences, separate count of non-finite derivatives,
# union of the two laws and mix-level rates
# ------------------------------------------------------------------------------
def bounded_dirs(pred, X, nm, cons, hh, lbs=None, ubs=None):
    # Returns per-direction masks: violation, non-finite derivative, adjusted
    # stencil and stencil below the lower bound.
    X = np.asarray(X, float)
    n = len(X)
    if lbs is None:
        lbs = {"wc": 1e-9, "t": 1.0 / 28.0}
    if ubs is None:
        ubs = {}
    viol, nonfin, adj, below = {}, {}, {}, {}
    for v, s in cons:
        j = nm.index(v)
        h = float(hh[j])
        x0 = X[:, j]
        lb = lbs.get(v, -np.inf)
        ub = ubs.get(v, np.inf)
        x_lo = x0 - h
        x_hi = x0 + h
        below_mask = x_lo < lb
        above_mask = x_hi > ub
        adj_mask = below_mask | above_mask

        # Central difference by default. A forward difference over [x0, x0 + h] is used
        # below the lower bound and a backward difference above the upper bound.
        Xp, Xm = X.copy(), X.copy()
        Xp[:, j] = x_hi
        Xm[:, j] = x_lo
        denom = np.full(n, 2.0 * h)

        if np.any(below_mask):
            Xm[below_mask, j] = np.maximum(x0[below_mask], lb)
            Xp[below_mask, j] = np.minimum(Xm[below_mask, j] + h, ub)
            denom[below_mask] = Xp[below_mask, j] - Xm[below_mask, j]

        if np.any(above_mask & (~below_mask)):
            m2 = above_mask & (~below_mask)
            Xp[m2, j] = np.minimum(x0[m2], ub)
            Xm[m2, j] = np.maximum(Xp[m2, j] - h, lb)
            denom[m2] = Xp[m2, j] - Xm[m2, j]

        fp = np.asarray(pred(Xp), float)
        fm = np.asarray(pred(Xm), float)
        d = (fp - fm) / np.maximum(denom, 1e-12)
        is_fin = np.isfinite(d) & np.isfinite(fp) & np.isfinite(fm) & (denom > 1e-12)
        viol[v] = is_fin & ((d * s) < -1e-8)
        nonfin[v] = ~is_fin
        adj[v] = adj_mask
        below[v] = below_mask
    return viol, nonfin, adj, below


def pcc1_bounded(pred, X, nm=pv.PI_NAMES, cons=pv.MONOTONE, h=0.02, hh=None,
                 mix_keys_arr=None, lbs=None):
    # Record-level rates and, when mix keys are given, mix-level rates.
    X = np.asarray(X, float)
    if hh is None:
        hh = np.maximum(h * (X.max(0) - X.min(0)), 1e-6)
    viol, nonfin, adj, below = bounded_dirs(pred, X, nm, cons, hh, lbs=lbs)
    v_list = [viol[v] for v, _ in cons]
    nf_list = [nonfin[v] for v, _ in cons]
    either_v = np.logical_or.reduce(v_list)
    either_nf = np.logical_or.reduce(nf_list)

    # Each record is a violation, non-finite or compliant.
    v0, v1 = cons[0][0], cons[1][0]
    res = {
        "n_records": len(X),
        "MVR_wc": float(viol[v0].mean()),
        "MVR_t": float(viol[v1].mean()),
        "MVR_union": float(either_v.mean()),
        "MVR_max": float(max(viol[v0].mean(), viol[v1].mean())),
        "nonfin_wc": int(nonfin[v0].sum()),
        "nonfin_t": int(nonfin[v1].sum()),
        "nonfin_any": int(either_nf.sum()),
        "adj_wc": int(adj[v0].sum()),
        "adj_t": int(adj[v1].sum()),
        "below_lb_wc": int(below[v0].sum()),
        "below_lb_t": int(below[v1].sum()),
        # Bounds for the case nonfin_any > 0 (counted as violation, or left out).
        "MVR_union_nf_as_viol": float((either_v | either_nf).mean()),
        "MVR_union_finite_only": float(either_v[~either_nf].mean()) if (~either_nf).any() else np.nan,
    }
    if mix_keys_arr is not None:
        df_m = pd.DataFrame({
            "mix": mix_keys_arr,
            "v_wc": viol[v0], "v_t": viol[v1], "v_u": either_v, "nf": either_nf
        }).groupby("mix", sort=False).any()
        res["n_mixes"] = len(df_m)
        res["mix_MVR_wc"] = float(df_m["v_wc"].mean())
        res["mix_MVR_t"] = float(df_m["v_t"].mean())
        res["mix_MVR_union"] = float(df_m["v_u"].mean())
        res["mix_nonfin_any"] = int(df_m["nf"].sum())
    return res


def pcc2_drawdown(pred, X, nm=pv.PI_NAMES, tn="t", nt=60, t_range=None):
    # PCC-2: largest fall below the running maximum along the age sweep.
    # Sweeps with non-finite predictions are counted and left out.
    X = np.asarray(X, float)
    n = len(X)
    if n == 0:
        return np.nan, 0, 0
    j = nm.index(tn)
    lo, hi = t_range if t_range else (1.0 / 28.0, 365.0 / 28.0)
    ts = np.linspace(lo, hi, nt)
    big_M = np.repeat(X, nt, axis=0)
    big_M[:, j] = np.tile(ts, n)
    F = np.asarray(pred(big_M), float).reshape(n, nt)
    fin_mask = np.all(np.isfinite(F), axis=1)
    valid = int(fin_mask.sum())
    invalid = n - valid
    if valid == 0:
        return np.nan, valid, invalid
    Fv = F[fin_mask]
    w = float(np.max(np.maximum.accumulate(Fv, axis=1) - Fv))
    return w, valid, invalid


def pcc3_convexity(pred, X, nm=pv.PI_NAMES, tn="t", nt=80, t_range=None):
    # PCC-3: share of interior grid points with a positive scaled second difference.
    X = np.asarray(X, float)
    n = len(X)
    if n == 0:
        return np.nan, 0, 0
    j = nm.index(tn)
    lo, hi = t_range if t_range else (1.0, 365.0 / 28.0)
    ts = np.linspace(lo, hi, nt)
    dt = ts[1] - ts[0]
    big_M = np.repeat(X, nt, axis=0)
    big_M[:, j] = np.tile(ts, n)
    F = np.asarray(pred(big_M), float).reshape(n, nt)
    fin_mask = np.all(np.isfinite(F), axis=1)
    valid = int(fin_mask.sum())
    invalid = n - valid
    if valid == 0:
        return np.nan, valid, invalid
    Fv = F[fin_mask]
    d2 = Fv[:, 2:] - 2.0 * Fv[:, 1:-1] + Fv[:, :-2]
    bad = int((d2 / (dt ** 2) > 1e-6).sum())
    tot = int(d2.size)
    return bad / max(tot, 1), valid, invalid


def pcc4_abrams(pred, X, nm=pv.PI_NAMES, wb="wc"):
    # PCC-4: least-squares slope of ln(fc) against w/c (predictions above 0.5 MPa).
    X = np.asarray(X, float)
    j = nm.index(wb)
    f = np.asarray(pred(X), float)
    ok = np.isfinite(f) & (f > 0.5)
    return np.nan if ok.sum() < 30 else float(np.polyfit(X[ok, j], np.log(f[ok]), 1)[0])


def evaluate(pred, Xtr, ytr, Xva, yva, Xte, yte, nm=pv.PI_NAMES, cons=pv.MONOTONE,
                 tn="t", t_range=None, cv_range=None, mix_keys_te=None, lbs=None):
    pt = np.asarray(pred(Xtr), float)
    pv_ = np.asarray(pred(Xva), float) if Xva is not None else None
    pe = np.asarray(pred(Xte), float)
    p1 = pcc1_bounded(pred, Xte, nm=nm, cons=cons, mix_keys_arr=mix_keys_te, lbs=lbs)
    dd, dd_val, dd_inv = pcc2_drawdown(pred, Xte, nm=nm, tn=tn, t_range=t_range)
    cv, cv_val, cv_inv = pcc3_convexity(pred, Xte, nm=nm, tn=tn, t_range=cv_range)
    abr = pcc4_abrams(pred, Xte, nm=nm, wb=cons[0][0])
    out = dict(
        R2_train=pv.r2(pt, ytr),
        R2_val=pv.r2(pv_, yva) if Xva is not None else np.nan,
        R2_test=pv.r2(pe, yte),
        RMSE_train=pv.rmse(pt, ytr),
        RMSE_test=pv.rmse(pe, yte),
        MAE_test=pv.mae(pe, yte),
        A20=pv.a20(pe, yte),
        Bias_test=float(np.mean(pe - yte)),
        Drawdown=dd, Drawdown_valid=dd_val, Drawdown_invalid=dd_inv,
        Convexity=cv, Convexity_valid=cv_val, Convexity_invalid=cv_inv,
        Abrams=abr,
    )
    out.update(p1)
    return out


# ------------------------------------------------------------------------------
# PGL with the output floor max(0, f), and PGL-exp (fitted to ln fc)
# ------------------------------------------------------------------------------
class PGLClip0:
    def __init__(self, k=0.9, age="hyp", signs=True, clip0=True):
        self.k, self.age, self.signs, self.clip0 = k, age, signs, clip0

    def fit(self, X, y):
        self.base = pv.PGL(k=self.k, age=self.age, signs=self.signs).fit(X, y)
        self.coef_ = self.base.coef_
        return self

    def predict_raw(self, X):
        return self.base.predict(X)

    def predict(self, X):
        y = self.base.predict(X)
        return np.maximum(0.0, y) if self.clip0 else y


class PGLExp:
    def __init__(self, k=0.9):
        self.k = k

    def fit(self, X, y):
        F = pv.pgl_basis(X, self.k, "hyp")
        A = np.c_[F, np.ones(len(F))]
        ly = np.log(np.maximum(y, 1e-6))
        b0 = np.linalg.lstsq(A, ly, rcond=None)[0]
        b0[:2] = np.maximum(b0[:2], 0.0)
        b0 = minimize(lambda b: float(((A @ b - ly) ** 2).sum()), b0,
                      jac=lambda b: 2.0 * (A.T @ (A @ b - ly)),
                      bounds=[(0, None), (0, None)] + [(None, None)] * 6,
                      method="L-BFGS-B", options=dict(maxiter=900)).x
        self.coef_ = b0
        return self

    def predict(self, X):
        return np.exp(np.clip(pv.pgl_basis(X, self.k, "hyp") @ self.coef_[:-1] + self.coef_[-1], -20, 20))


# ------------------------------------------------------------------------------
# PCC-5: dimensional audit of a closed-form expression, exponents [M, L, T]
# ------------------------------------------------------------------------------
DIM_ZERO = (0.0, 0.0, 0.0)


def _dim_close(a, b, tol=1e-9):
    return all(abs(x - y) <= tol for x, y in zip(a, b))


def _eval_dim_node(node, var_dims, term_logs):
    if isinstance(node, ast.Expression):
        return _eval_dim_node(node.body, var_dims, term_logs)
    if isinstance(node, ast.Constant):
        # Numbers are dimensionless. Dimensional constants are passed by name in var_dims.
        return DIM_ZERO, True, f"{node.value}"
    if isinstance(node, ast.Name):
        if node.id not in var_dims:
            raise KeyError(f"Unknown symbol {node.id}")
        return var_dims[node.id], True, node.id
    if isinstance(node, ast.UnaryOp):
        d, ok, txt = _eval_dim_node(node.operand, var_dims, term_logs)
        if isinstance(node.op, (ast.UAdd, ast.USub)):
            return d, ok, f"(-{txt})"
        raise ValueError(f"Unsupported unary {node.op}")
    if isinstance(node, ast.BinOp):
        d1, ok1, t1 = _eval_dim_node(node.left, var_dims, term_logs)
        d2, ok2, t2 = _eval_dim_node(node.right, var_dims, term_logs)
        if isinstance(node.op, (ast.Add, ast.Sub)):
            same = _dim_close(d1, d2)
            ok = ok1 and ok2 and same
            if not same:
                term_logs.append(f"DIM_MISMATCH({t1}{d1} +/- {t2}{d2})")
            return (d1 if ok else None), ok, f"({t1}+{t2})"
        if isinstance(node.op, ast.Mult):
            if d1 is None or d2 is None:
                return None, False, f"({t1}*{t2})"
            return tuple(x + y for x, y in zip(d1, d2)), (ok1 and ok2), f"({t1}*{t2})"
        if isinstance(node.op, ast.Div):
            if d1 is None or d2 is None:
                return None, False, f"({t1}/{t2})"
            return tuple(x - y for x, y in zip(d1, d2)), (ok1 and ok2), f"({t1}/{t2})"
        if isinstance(node.op, ast.Pow):
            if isinstance(node.right, ast.Constant) and isinstance(node.right.value, (int, float)):
                p = float(node.right.value)
                if d1 is None:
                    return None, False, f"({t1}**{p})"
                return tuple(x * p for x in d1), ok1, f"({t1}**{p})"
            if d1 is not None and _dim_close(d1, DIM_ZERO) and d2 is not None and _dim_close(d2, DIM_ZERO):
                return DIM_ZERO, (ok1 and ok2), f"({t1}**{t2})"
            term_logs.append(f"DIM_POW_NONCONST({t1}^{t2})")
            return None, False, f"({t1}**{t2})"
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = node.func.id
        d, ok, txt = _eval_dim_node(node.args[0], var_dims, term_logs)
        if fn in ("ln", "log", "exp", "sin", "cos"):
            is0 = (d is not None) and _dim_close(d, DIM_ZERO)
            if not is0:
                term_logs.append(f"DIM_TRANSCENDENTAL({fn}({txt}) arg_dim={d})")
            return (DIM_ZERO if is0 else None), (ok and is0), f"{fn}({txt})"
        if fn == "sqrt":
            if d is None:
                return None, False, f"sqrt({txt})"
            return tuple(0.5 * x for x in d), ok, f"sqrt({txt})"
        if fn in ("abs", "sign"):
            if fn == "sign":
                return DIM_ZERO, ok, f"sign({txt})"
            return d, ok, f"abs({txt})"
    raise ValueError(f"Unsupported AST node: {ast.dump(node)}")


def split_top_add_terms(expr_str):
    tree = ast.parse(expr_str, mode="eval").body
    terms = []
    def collect(nd):
        if isinstance(nd, ast.BinOp) and isinstance(nd.op, (ast.Add, ast.Sub)):
            collect(nd.left)
            collect(nd.right)
        else:
            terms.append(ast.unparse(nd))
    collect(tree)
    return terms


def dim_audit(expr_str, var_dims, target_dim=(1.0, -1.0, -2.0), standardised_inputs=False):
    # Share of top-level additive terms with the dimension of stress, M L^-1 T^-2.
    if standardised_inputs:
        return dict(applicable=False, reason="Standardised inputs (z-score) with empirical output scale; PCC-5 cannot discriminate.",
                    pcc5_rate=None, terms=[])
    terms = split_top_add_terms(expr_str)
    term_results = []
    n_pass = 0
    for ts in terms:
        logs = []
        try:
            d, ok, _ = _eval_dim_node(ast.parse(ts, mode="eval"), var_dims, logs)
            matches_target = ok and (d is not None) and _dim_close(d, target_dim)
            if ok and d is not None and not matches_target:
                logs.append(f"TARGET_MISMATCH(term_dim={d} != {target_dim})")
            passed = bool(ok and matches_target)
        except Exception as exc:
            d, passed = None, False
            logs.append(f"PARSE_ERR({exc})")
        if passed:
            n_pass += 1
        term_results.append(dict(term=ts, dim=d, passed=passed, issues=logs))
    return dict(applicable=True, n_terms=len(terms), n_pass=n_pass,
                pcc5_rate=n_pass / max(len(terms), 1), terms=term_results)


def run_unit_tests():
    # A non-finite derivative and a stencil below the 1 d bound
    def f_sing(X):
        X = np.asarray(X, float)
        out = -X[:, 0] + X[:, 6]
        out[X[:, 0] > 0.5] = np.nan
        return out
    X_t = np.array([[0.4, 0, 0, 0, 0, 0, 0.0357], [0.6, 0, 0, 0, 0, 0, 0.5]])
    r = pcc1_bounded(f_sing, X_t, h=0.02)
    assert r["nonfin_any"] >= 1, r
    assert r["below_lb_t"] == 1, r
    # wc - t breaks both laws at every record
    r_bad = pcc1_bounded(lambda X: X[:, 0] - X[:, 6], np.array([[0.5, 0, 0, 0, 0, 0, 0.5], [0.6, 0, 0, 0, 0, 0, 0.8]]), h=0.02)
    assert r_bad["MVR_wc"] == 1.0 and r_bad["MVR_t"] == 1.0 and r_bad["MVR_union"] == 1.0, r_bad
    dd_val, v_cnt, inv_cnt = pcc2_drawdown(lambda X: np.full(len(X), np.nan), X_t)
    assert np.isnan(dd_val) and v_cnt == 0 and inv_cnt == 2

    # PCC-5: every PGL term passes, c_t*sin(Age) fails
    dims = {
        "c_int": (1, -1, -2), "c_t": (1, -1, -2), "c_wc": (1, -1, -2),
        "c_slag": (1, -1, -2), "c_sp": (1, -1, -2), "c_scm": (1, -1, -2),
        "c_ab": (1, -1, -2), "c_sand": (1, -1, -2),
        "wc": DIM_ZERO, "tau": DIM_ZERO, "Pi_slag": DIM_ZERO, "Pi_sp": DIM_ZERO,
        "Pi_scm": DIM_ZERO, "Pi_ab": DIM_ZERO, "Pi_sand": DIM_ZERO,
        "Age": (0, 0, 1), "C": (1, -3, 0), "k": DIM_ZERO
    }
    pgl_expr = "c_int + c_t*(tau/(k+tau)) + c_wc*(1/wc) + c_slag*Pi_slag + c_sp*Pi_sp + c_scm*Pi_scm + c_ab*Pi_ab + c_sand*Pi_sand"
    a_pgl = dim_audit(pgl_expr, dims)
    assert a_pgl["pcc5_rate"] == 1.0, a_pgl
    a_bad = dim_audit("c_int + c_t*sin(Age)", dims)
    assert a_bad["pcc5_rate"] == 0.5, a_bad
    print("PCC checks passed")


if __name__ == "__main__":
    run_unit_tests()
