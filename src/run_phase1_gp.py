# -*- coding: utf-8 -*-
"""Mix-grouped principal protocol (RUN02, including the grouped GP searches) and the
30 repeated splits with corrected comparisons and mix bootstrap intervals (RUN03)."""
import json
import os
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from scipy.stats import t as student_t

import physics_v40_all as pv
import physics_v41_core as pc

STAMP = "20261126"  # date label of the archived runs


def make_run_dir(run_tag, cfg):
    rid = f"{run_tag}-v41-{STAMP}"
    d = os.path.join(pc.RUN_ROOT, rid)
    os.makedirs(d, exist_ok=True)
    json.dump(cfg, open(os.path.join(d, "config.json"), "w", encoding="utf-8"), indent=2)
    return rid, d


def nadeau_bengio_ci(diffs, n_train, n_test, alpha=0.05):
    # Corrected resampled t-test of Nadeau and Bengio (2003) with its 95 % interval
    diffs = np.asarray(diffs, float)
    K = len(diffs)
    mean_d = float(np.mean(diffs))
    s2 = float(np.var(diffs, ddof=1))
    corr_var = (1.0 / K + n_test / n_train) * s2
    se = np.sqrt(max(corr_var, 1e-18))
    t_stat = mean_d / se
    p_val = float(2.0 * student_t.sf(abs(t_stat), df=K - 1))
    t_crit = float(student_t.ppf(1.0 - alpha / 2.0, df=K - 1))
    return mean_d, mean_d - t_crit * se, mean_d + t_crit * se, t_stat, p_val


def main():
    t0 = time.time()
    df_u = pv.load_data(pc.DATA_UCI)
    X_u, y_u = pv.build_pi(df_u)
    Xv_u = X_u.values
    keys_u = pv.mix_keys(df_u)

    # ==========================================================================
    # RUN02: eleven models on the five mix-grouped splits
    # ==========================================================================
    rid2, d2 = make_run_dir("RUN02", {"protocol": "Grouped_70_20_10", "seeds": pv.SEEDS, "gp_pop": 600, "gp_gen": 45})
    gp_dir2 = os.path.join(d2, "gp_grouped_runs")
    os.makedirs(gp_dir2, exist_ok=True)

    rows2 = []
    for sd in pv.SEEDS:
        tr, va, te, nmix, ndup = pv.grouped_split(df_u, sd)
        preds = {}
        for mdl, cons in (("DCSR", pv.MONOTONE), ("SR-uncon", [])):
            jpath = os.path.join(gp_dir2, f"grouped_{mdl}_{sd}.json")
            if os.path.exists(jpath):
                rec = json.load(open(jpath, encoding="utf-8"))
            else:
                tg = time.time()
                fr, sc = pv.evolve(Xv_u[tr], y_u[tr], pv.PI_NAMES, cons, 600, 45, seed=sd)
                be = max(fr, key=lambda e: -e["mse"])
                rec = dict(kind="grouped", model=mdl, seed=sd, selected_complexity=int(be["complexity"]),
                           init_acceptance=sc,
                           front=[dict(complexity=int(e["complexity"]), train_mse=float(e["mse"]),
                                       test_r2=pv.r2(pv.gp_pred(e, Xv_u[te]), y_u[te]),
                                       a=float(e["scale"][0]), b=float(e["scale"][1]),
                                       expr=pv.sx(e["tree"], pv.PI_NAMES),
                                       expr_full=pv.sx_full(e["tree"], pv.PI_NAMES),
                                       tree=pv.tree_to_json(e["tree"])) for e in fr])
                json.dump(rec, open(jpath, "w", encoding="utf-8"), ensure_ascii=False)
                print(f"  GP {mdl} seed {sd}: C = {be['complexity']} ({time.time()-tg:.1f} s)", flush=True)
            preds[mdl] = pv.run_pred(rec)

        preds["PGL"] = pc.PGLClip0(clip0=True).fit(Xv_u[tr], y_u[tr]).predict
        for mdl in ["RF", "GB", "SVR", "MLP", "MLP-light", "RF-mono", "HGB", "HGB-mono"]:
            preds[mdl] = pv.fit_predict(mdl, Xv_u[tr], y_u[tr], sd)[1]

        for mdl, fn in preds.items():
            ev_b = pc.evaluate(fn, Xv_u[tr], y_u[tr], Xv_u[va], y_u[va], Xv_u[te], y_u[te], mix_keys_te=keys_u[te])
            # plain central differences without the age bound (Table S14)
            r_old, w_old, ei_old = pv.mvr(fn, Xv_u[te], pv.PI_NAMES, pv.MONOTONE, h=0.02)
            rows2.append(dict(Model=mdl, Seed=sd, n_train=len(tr), n_val=len(va), n_test=len(te),
                              **ev_b, old_MVR_max=w_old, old_MVR_wc=r_old["wc"], old_MVR_t=r_old["t"], old_MVR_union=ei_old))
        print(f"[RUN02] seed {sd} done ({time.time()-t0:.1f} s)", flush=True)

    df_r2 = pd.DataFrame(rows2)
    df_r2.to_csv(os.path.join(d2, "grouped_all_models.csv"), index=False)

    # ==========================================================================
    # RUN03: seeds 100-129 under both protocols, corrected comparisons and
    # mix bootstrap intervals (B = 2000) on the five main grouped test sets
    # ==========================================================================
    rid3, d3 = make_run_dir("RUN03", {"seeds30": pv.SEEDS30, "B_cluster": 2000, "models": ["PGL", "RF", "GB", "SVR", "MLP", "RF-mono", "HGB", "HGB-mono"]})
    rows30_grp, rows30_rnd = [], []
    models30 = ["PGL", "RF", "GB", "SVR", "MLP", "RF-mono", "HGB", "HGB-mono"]
    for sd in pv.SEEDS30:
        tr, va, te, _, _ = pv.grouped_split(df_u, sd)
        for mdl in models30:
            fn = pc.PGLClip0(clip0=True).fit(Xv_u[tr], y_u[tr]).predict if mdl == "PGL" else pv.fit_predict(mdl, Xv_u[tr], y_u[tr], sd)[1]
            p1 = pc.pcc1_bounded(fn, Xv_u[te], mix_keys_arr=keys_u[te])
            pe = fn(Xv_u[te])
            rows30_grp.append(dict(protocol="Grouped", Model=mdl, Seed=sd, n_train=len(tr), n_test=len(te),
                                   R2_test=pv.r2(pe, y_u[te]), RMSE_test=pv.rmse(pe, y_u[te]), **p1))
        tr_r, va_r, te_r = pv.split(len(y_u), sd)
        for mdl in models30:
            fn = pc.PGLClip0(clip0=True).fit(Xv_u[tr_r], y_u[tr_r]).predict if mdl == "PGL" else pv.fit_predict(mdl, Xv_u[tr_r], y_u[tr_r], sd)[1]
            p1 = pc.pcc1_bounded(fn, Xv_u[te_r], mix_keys_arr=keys_u[te_r])
            pe = fn(Xv_u[te_r])
            rows30_rnd.append(dict(protocol="Random", Model=mdl, Seed=sd, n_train=len(tr_r), n_test=len(te_r),
                                   R2_test=pv.r2(pe, y_u[te_r]), RMSE_test=pv.rmse(pe, y_u[te_r]), **p1))

    df30_g = pd.DataFrame(rows30_grp); df30_r = pd.DataFrame(rows30_rnd)
    pd.concat([df30_g, df30_r], ignore_index=True).to_csv(os.path.join(d3, "thirty_splits_bounded.csv"), index=False)

    # paired differences, corrected tests and rank-biserial correlation
    pairs = [("PGL", m) for m in models30[1:]] + [("GB", "HGB-mono"), ("HGB", "HGB-mono"), ("RF", "RF-mono")]
    nb_rows = []
    for proto, dfp in [("Grouped", df30_g), ("Random", df30_r)]:
        n_tr_m = float(dfp.n_train.mean()); n_te_m = float(dfp.n_test.mean())
        for a, b in pairs:
            for met in ("R2_test", "MVR_union"):
                va_ = dfp[dfp.Model == a].sort_values("Seed")[met].values
                vb_ = dfp[dfp.Model == b].sort_values("Seed")[met].values
                diffs = va_ - vb_
                nz = diffs[~np.isclose(diffs, 0, atol=1e-12)]
                md, lo, hi, ts, pv_nb = nadeau_bengio_ci(diffs, n_tr_m, n_te_m)
                win_rate = float(np.mean(diffs > 0))
                if len(nz) > 0:
                    # matched-pairs rank-biserial correlation with average ranks for ties
                    n_nz = len(nz)
                    tot_r = n_nz * (n_nz + 1) / 2.0
                    pos_r = float(np.sum(rankdata(np.abs(nz))[nz > 0]))
                    neg_r = tot_r - pos_r
                    r_rb = (pos_r - neg_r) / tot_r
                else:
                    r_rb = 0.0
                nb_rows.append(dict(
                    protocol=proto, metric=met, comparison=f"{a} vs {b}",
                    mean_diff=md, nb_ci95_lo=lo, nb_ci95_hi=hi, nb_t=ts, nb_p=pv_nb,
                    pct025=float(np.quantile(diffs, 0.025)), pct975=float(np.quantile(diffs, 0.975)),
                    win_rate_a_gt_b=win_rate, rank_biserial=r_rb
                ))
    pd.DataFrame(nb_rows).to_csv(os.path.join(d3, "nadeau_bengio_and_effect_sizes.csv"), index=False)

    # resample whole test mixes of the fitted models
    cl_rows = []
    rng_cl = np.random.default_rng(42)
    for sd in pv.SEEDS:
        tr, va, te, _, _ = pv.grouped_split(df_u, sd)
        te_keys = keys_u[te]
        uniq_te = pd.unique(te_keys)
        k2p = {k: np.where(te_keys == k)[0] for k in uniq_te}
        for mdl in ["PGL", "RF", "GB", "SVR", "MLP", "HGB-mono"]:
            fn = pc.PGLClip0(clip0=True).fit(Xv_u[tr], y_u[tr]).predict if mdl == "PGL" else pv.fit_predict(mdl, Xv_u[tr], y_u[tr], sd)[1]
            pe = fn(Xv_u[te])
            p1_te = pc.bounded_dirs(fn, Xv_u[te], pv.PI_NAMES, pv.MONOTONE,
                                    np.maximum(0.02 * (Xv_u[te].max(0) - Xv_u[te].min(0)), 1e-6))
            viol_u = np.logical_or(p1_te[0]["wc"], p1_te[0]["t"])
            r2_b, rmse_b, mvru_b = [], [], []
            for _ in range(2000):
                sk = uniq_te[rng_cl.integers(0, len(uniq_te), len(uniq_te))]
                idx_b = np.concatenate([k2p[k] for k in sk])
                r2_b.append(pv.r2(pe[idx_b], y_u[te][idx_b]))
                rmse_b.append(pv.rmse(pe[idx_b], y_u[te][idx_b]))
                mvru_b.append(float(viol_u[idx_b].mean()))
            cl_rows.append(dict(
                seed=sd, Model=mdl,
                R2_pt=pv.r2(pe, y_u[te]), R2_ci_lo=float(np.quantile(r2_b, 0.025)), R2_ci_hi=float(np.quantile(r2_b, 0.975)),
                RMSE_pt=pv.rmse(pe, y_u[te]), RMSE_ci_lo=float(np.quantile(rmse_b, 0.025)), RMSE_ci_hi=float(np.quantile(rmse_b, 0.975)),
                MVRu_pt=float(viol_u.mean()), MVRu_ci_lo=float(np.quantile(mvru_b, 0.025)), MVRu_ci_hi=float(np.quantile(mvru_b, 0.975))
            ))
    pd.DataFrame(cl_rows).to_csv(os.path.join(d3, "test_cluster_bootstrap_2000.csv"), index=False)
    print(f"[RUN02, RUN03] done in {time.time()-t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
