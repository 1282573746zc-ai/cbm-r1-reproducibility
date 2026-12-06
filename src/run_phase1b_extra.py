# -*- coding: utf-8 -*-
"""Split index file and estimator settings (RUN18), domain conditions of the compact
DCSR members (RUN12) and the differential-evolution search of the inverse design (RUN16)."""
import json
import os

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution
from sklearn.neighbors import NearestNeighbors

import physics_v40_all as pv
import physics_v41_core as pc
import study_paths

STAMP = "20261126"  # date label of the archived runs


def main():
    df_u = pv.load_data(pc.DATA_UCI)
    X_u, y_u = pv.build_pi(df_u)
    Xv_u = X_u.values
    keys_u = pv.mix_keys(df_u)

    _d1030 = pd.read_excel(str(study_paths.UCI_RAW))
    C_u = _d1030.iloc[:, 0].values.astype(float)
    W_u = _d1030.iloc[:, 3].values.astype(float)
    df_e = pv.load_data(pc.DATA_EXT)

    # RUN18: training, validation and test indices of all 80 partitions, estimator settings
    d18 = os.path.join(pc.RUN_ROOT, f"RUN18-v41-{STAMP}")
    sp_dir = os.path.join(d18, "splits")
    os.makedirs(sp_dir, exist_ok=True)
    split_manifest = []
    for ds_name, df_ds in [("UCI", df_u), ("EXT", df_e)]:
        for sd in pv.SEEDS:
            tr, va, te = pv.split(len(df_ds), sd)
            for part, arr in [("train", tr), ("val", va), ("test", te)]:
                split_manifest.append(dict(dataset=ds_name, protocol="Random", seed=sd, split=part, n=len(arr), indices=json.dumps(arr.tolist())))
            trg, vag, teg, _, _ = pv.grouped_split(df_ds, sd)
            for part, arr in [("train", trg), ("val", vag), ("test", teg)]:
                split_manifest.append(dict(dataset=ds_name, protocol="Grouped", seed=sd, split=part, n=len(arr), indices=json.dumps(arr.tolist())))
    for sd in pv.SEEDS30:
        tr, va, te = pv.split(len(df_u), sd)
        trg, vag, teg, _, _ = pv.grouped_split(df_u, sd)
        for proto, tr_, va_, te_ in [("Random30", tr, va, te), ("Grouped30", trg, vag, teg)]:
            for part, arr in [("train", tr_), ("val", va_), ("test", te_)]:
                split_manifest.append(dict(dataset="UCI", protocol=proto, seed=sd, split=part, n=len(arr), indices=json.dumps(arr.tolist())))
    pd.DataFrame(split_manifest).to_csv(os.path.join(sp_dir, "all_split_indices.csv"), index=False)

    models_cfg = {
        "PGL": {"basis": "max(0, c0 + c1*(tau/(0.9+tau)) + c2*(1/wc) + c3*Pi_slag + c4*Pi_sp + c5*Pi_scm + c6*Pi_ab + c7*Pi_sand)",
                "solver": "scipy.optimize.minimize(L-BFGS-B, maxiter=900)", "constraints": {"c1>=0": True, "c2>=0": True, "output_floor": "max(0, f)"},
                "t_ref_d": 28.0, "k": 0.9},
        "DCSR": {"pop_size": pv.GP_POP, "generations": pv.GP_GEN, "monotone": pv.MONOTONE, "search_screen_points": 400},
        "SR-uncon": {"pop_size": pv.GP_POP, "generations": pv.GP_GEN, "monotone": []},
    }
    for mdl in ["RF", "GB", "SVR", "MLP", "MLP-light", "RF-mono", "HGB", "HGB-mono"]:
        est = pv.make_model(mdl, 42)
        models_cfg[mdl] = {"class": type(est).__name__, "params": {k: str(v) for k, v in est.get_params().items()}}
    json.dump(models_cfg, open(os.path.join(d18, "models_config.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"[RUN18] {len(split_manifest)} index lists saved", flush=True)

    # RUN12: full-precision members of the random seed-42 front and the sign of Pi_ab
    # over all UCI records (C12 keeps both directions wherever Pi_ab > 0)
    d12 = os.path.join(pc.RUN_ROOT, f"RUN12-v41-{STAMP}")
    os.makedirs(d12, exist_ok=True)
    json.dump({"seed": 42, "complexities": [9, 12, 16, 41]},
              open(os.path.join(d12, "config.json"), "w", encoding="utf-8"), indent=2)
    rec42 = json.load(open(os.path.join(pc.V39_RUNS, "main_DCSR_42.json"), encoding="utf-8"))
    ana_rows = []
    for c_target in (9, 12, 16, 41):
        ents = [e for e in rec42["front"] if e["complexity"] == c_target]
        if not ents:
            continue
        e = ents[0]
        ana_rows.append(dict(
            complexity=c_target, a=e["a"], b=e["b"], expr=e["expr"], expr_full=e["expr_full"],
            frac_Pi_ab_gt0=float(np.mean(Xv_u[:, 4] > 0)),
            frac_Pi_ab_le0=float(np.mean(Xv_u[:, 4] <= 0)),
            min_Pi_ab=float(Xv_u[:, 4].min()),
            frac_Pi_scm_minus_wc_near0=float(np.mean(np.abs(Xv_u[:, 1] - Xv_u[:, 0]) < 0.02))
        ))
    pd.DataFrame(ana_rows).to_csv(os.path.join(d12, "dcsr_front_expressions_and_domains.csv"), index=False)
    print("[RUN12] done", flush=True)

    # RUN16: differential evolution with five restarts (seeds 42, 0, 1, 7, 2024)
    d16 = os.path.join(pc.RUN_ROOT, f"RUN16-v41-{STAMP}")
    os.makedirs(d16, exist_ok=True)
    tr_g, va_g, te_g, _, _ = pv.grouped_split(df_u, 42)
    R7_all = np.c_[C_u, W_u, df_u["BFS"].values, df_u["FA"].values, df_u["SP"].values, df_u["CA"].values, df_u["FIA"].values]
    R7_tr = R7_all[tr_g]
    bounds7 = [(float(R7_tr[:, i].min()), float(R7_tr[:, i].max())) for i in range(7)]
    mass_lo, mass_hi = float(R7_tr.sum(1).min()), float(R7_tr.sum(1).max())
    mu7, sd7 = R7_tr.mean(0), np.maximum(R7_tr.std(0), 1e-9)
    nn5 = NearestNeighbors(n_neighbors=5).fit((R7_tr - mu7) / sd7)
    tr_dists, _ = nn5.kneighbors((R7_tr - mu7) / sd7)
    ad_thresh = float(np.quantile(tr_dists[:, 1:].mean(1), 0.95))
    nn3_all = NearestNeighbors(n_neighbors=3).fit((R7_all[df_u["Age"].values == 28] - mu7) / sd7)
    df_28_only = df_u[df_u["Age"].values == 28].reset_index(drop=True)

    def raw7_to_pi(R7_mat):
        C, W, B, F, S, CA, FI = [R7_mat[:, i] for i in range(7)]
        wc = W / np.maximum(C, 1e-9)
        scm = B + F
        return np.c_[wc, scm / (scm + CA + 1e-9), B / (scm + 1e-9), S / 400.0,
                     (CA + FI) / 1000.0 - scm / 400.0, FI / (CA + FI + 1e-9), np.ones(len(C))]

    opt_models = {}
    for mdl in ["GB", "RF", "SVR", "MLP", "HGB", "HGB-mono", "PGL"]:
        opt_models[mdl] = pc.PGLClip0(clip0=True).fit(Xv_u[tr_g], y_u[tr_g]).predict if mdl == "PGL" else pv.fit_predict(mdl, Xv_u[tr_g], y_u[tr_g], 42)[1]

    hh_wc = np.array([0.02 * (Xv_u[:, 0].max() - Xv_u[:, 0].min())] * 7)
    de_rows = []
    for mdl, fn in opt_models.items():
        for use_ad in (False, True):
            for pcc_screen in (False, True):
                best_obj, best_x = np.inf, None
                for sd in pv.SEEDS:
                    def obj_vec(X_pop):
                        # with vectorized=True SciPy passes the population as shape (7, S)
                        X_t = np.asarray(X_pop, float).T  # shape (S, 7)
                        S = len(X_t)
                        tot_m = X_t.sum(axis=1)
                        pen = np.zeros(S)
                        m_lo = tot_m < mass_lo
                        m_hi = tot_m > mass_hi
                        pen[m_lo] += 1000.0 * (mass_lo - tot_m[m_lo] + 1.0)
                        pen[m_hi] += 1000.0 * (tot_m[m_hi] - mass_hi + 1.0)
                        if use_ad:
                            dist_ad = nn5.kneighbors((X_t - mu7) / sd7)[0].mean(axis=1)
                            bad_ad = dist_ad > ad_thresh
                            pen[bad_ad] += 1000.0 * (dist_ad[bad_ad] - ad_thresh + 1.0)
                        pi = raw7_to_pi(X_t)
                        pred_fc = np.asarray(fn(pi), float)
                        bad_fc = pred_fc < 40.0
                        pen[bad_fc] += 1000.0 * (40.0 - pred_fc[bad_fc] + 1.0)
                        if pcc_screen:
                            p1 = pc.bounded_dirs(fn, pi, pv.PI_NAMES, [("wc", -1)], hh_wc, lbs={"wc": 1e-9, "t": 1/28.0})
                            pen[p1[0]["wc"]] += 5000.0
                        return X_t[:, 0] + pen
                    res = differential_evolution(obj_vec, bounds7, seed=sd, maxiter=50, popsize=8,
                                                 polish=False, vectorized=True, updating="deferred")
                    if res.fun < best_obj:
                        best_obj, best_x = res.fun, res.x.copy()
                x2 = best_x.reshape(1, 7)
                pi = raw7_to_pi(x2)
                pred_fc = float(fn(pi)[0])
                p1 = pc.bounded_dirs(fn, pi, pv.PI_NAMES, [("wc", -1)], hh_wc, lbs={"wc": 1e-9, "t": 1/28.0})
                dist_ad = float(nn5.kneighbors((x2 - mu7) / sd7)[0].mean())
                tot_m = float(x2.sum())
                feasible = (pred_fc >= 40.0 - 1e-4) and (mass_lo <= tot_m <= mass_hi) and ((not use_ad) or (dist_ad <= ad_thresh)) and ((not pcc_screen) or (not p1[0]["wc"][0]))
                _, idx_nn3 = nn3_all.kneighbors(((x2 - mu7) / sd7))
                nn3_fc = df_28_only.iloc[idx_nn3[0]]["fc"].values
                de_rows.append(dict(
                    Model=mdl, ad_mode=("With_AD" if use_ad else "No_AD"),
                    screen_mode=("PCC_Screened" if pcc_screen else "Unscreened"),
                    feasible=bool(feasible), C=float(best_x[0]), W=float(best_x[1]),
                    wc=float(best_x[1]/best_x[0]), BFS=float(best_x[2]), FA=float(best_x[3]),
                    SP=float(best_x[4]), CA=float(best_x[5]), FIA=float(best_x[6]),
                    in_local_abrams_viol=bool(p1[0]["wc"][0]),
                    pred_own=pred_fc,
                    pred_PGL=float(opt_models["PGL"](pi)[0]),
                    pred_HGBmono=float(opt_models["HGB-mono"](pi)[0]),
                    nn3_obs_28d_fc=";".join(f"{v:.2f}" for v in nn3_fc),
                    nn3_mean_fc=float(np.mean(nn3_fc)),
                ))
    pd.DataFrame(de_rows).to_csv(os.path.join(d16, "mix_optimisation_de_5restarts.csv"), index=False)
    print("[RUN16] differential evolution done", flush=True)


if __name__ == "__main__":
    main()
