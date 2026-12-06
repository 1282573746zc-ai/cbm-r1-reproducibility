# -*- coding: utf-8 -*-
"""Experiments that need no new GP search (version 4.1): RUN00, RUN01, RUN04-RUN11
and RUN13-RUN17. The random-split GP fronts are read from archives/random."""
import glob
import json
import os
import platform
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors

import physics_v40_all as pv
import physics_v41_core as pc
import published_eq8
import study_paths

STAMP = "20261126"  # date label of the archived runs


def make_run_dir(run_tag, config_dict):
    rid = f"{run_tag}-v41-{STAMP}"
    d = os.path.join(pc.RUN_ROOT, rid)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config_dict, f, indent=2, ensure_ascii=False)
    return rid, d


def load_v39_archives():
    runs = {}
    for p in glob.glob(os.path.join(pc.V39_RUNS, "*.json")):
        bn = os.path.basename(p)[:-5]
        parts = bn.split("_")
        kind, model, seed = parts[0], "_".join(parts[1:-1]), int(parts[-1])
        runs[(kind, model, seed)] = json.load(open(p, encoding="utf-8"))
    return runs


def main():
    t_start = time.time()
    df_u = pv.load_data(pc.DATA_UCI)
    X_u, y_u = pv.build_pi(df_u)
    Xv_u = X_u.values
    rawX_u = df_u[pv.RAW_NAMES].values
    keys_u = pv.mix_keys(df_u)
    sha_u = pc.sha8_file(pc.DATA_UCI)

    # Cement and water contents from the nine-column UCI sheet. df_u is left unchanged
    # so that the mix keys stay those of the eight-column modelling table.
    _d1030 = pd.read_excel(str(study_paths.UCI_RAW))
    C_u = _d1030.iloc[:, 0].values.astype(float)
    W_u = _d1030.iloc[:, 3].values.astype(float)
    assert np.allclose(
        _d1030[["BlastFurnaceSlag", "FlyAshComponent", "SuperplasticizerComponent",
                "CoarseAggregateComponent", "FineAggregateComponent", "AgeInDays", "Strength"]].values,
        df_u[["BFS", "FA", "SP", "CA", "FIA", "Age", "fc"]].values
    ), "row order of the two UCI sheets differs"
    assert np.max(np.abs(W_u / C_u - df_u["wc"].values)) < 6e-4, "w/c differs between the two UCI sheets"

    df_e = pv.load_data(pc.DATA_EXT)
    X_e, y_e = pv.build_pi(df_e)
    Xv_e = X_e.values
    keys_e = pv.mix_keys(df_e)
    sha_e = pc.sha8_file(pc.DATA_EXT)

    runs_v39 = load_v39_archives()
    print(f"GP archives loaded: {len(runs_v39)}", flush=True)

    # ==========================================================================
    # RUN00: software versions and data hashes
    # ==========================================================================
    rid0, d0 = make_run_dir("RUN00", {"purpose": "software versions and data checksums"})
    env_info = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": __import__("scipy").__version__,
        "sklearn": __import__("sklearn").__version__,
        "uci_sha8": sha_u, "ext_sha8": sha_e,
        "v39_archives": len(runs_v39),
    }
    json.dump(env_info, open(os.path.join(d0, "env.json"), "w", encoding="utf-8"), indent=2)
    print(f"[RUN00] {env_info}", flush=True)

    # ==========================================================================
    # RUN01: duplicates, mix keys and shared mixes between training and test sets
    # ==========================================================================
    rid1, d1 = make_run_dir("RUN01", {"uci_seeds": pv.SEEDS, "seeds30": pv.SEEDS30, "ext_seeds": pv.SEEDS})
    leak_rows = []
    for ds_name, df_ds, keys_ds, sha_ds, seed_list in [
        ("UCI_main5", df_u, keys_u, sha_u, pv.SEEDS),
        ("UCI_30", df_u, keys_u, sha_u, pv.SEEDS30),
        ("EXT_main5", df_e, keys_e, sha_e, pv.SEEDS),
    ]:
        dup_mask = df_ds.duplicated(keep="first").values
        row_tuples = [tuple(r) for r in df_ds.values]
        for sd in seed_list:
            tr, va, te = pv.split(len(df_ds), sd)
            tr_keys = set(keys_ds[tr])
            te_keys = keys_ds[te]
            tr_rows = set(row_tuples[i] for i in tr)
            dup_cross = sum(1 for i in te if row_tuples[i] in tr_rows)
            leak_rec = sum(1 for k in te_keys if k in tr_keys)
            leak_mix = len(set(te_keys) & tr_keys)
            leak_rows.append(dict(dataset=ds_name, protocol="Random", seed=sd,
                                  n_total=len(df_ds), n_dup=int(dup_mask.sum()), n_mix_total=len(pd.unique(keys_ds)),
                                  test_records=len(te), test_mixes=len(set(te_keys)),
                                  shared_mix_records=leak_rec, shared_mixes=leak_mix, exact_dup_cross=dup_cross))
        if ds_name != "UCI_30":
            for sd in seed_list:
                tr, va, te, nmix, ndup = pv.grouped_split(df_ds, sd)
                tr_keys = set(keys_ds[tr]); te_keys = keys_ds[te]
                leak_rows.append(dict(dataset=ds_name, protocol="Grouped", seed=sd,
                                      n_total=len(df_ds)-ndup, n_dup=ndup, n_mix_total=nmix,
                                      test_records=len(te), test_mixes=len(set(te_keys)),
                                      shared_mix_records=sum(1 for k in te_keys if k in tr_keys),
                                      shared_mixes=len(set(te_keys) & tr_keys), exact_dup_cross=0))
    df_leak = pd.DataFrame(leak_rows)
    df_leak.to_csv(os.path.join(d1, "leakage_audit.csv"), index=False)
    r42 = df_leak[(df_leak.dataset=="UCI_main5")&(df_leak.protocol=="Random")&(df_leak.seed==42)].iloc[0]
    assert r42.test_records == 103 and r42.test_mixes == 91 and r42.shared_mix_records == 80 and r42.shared_mixes == 68
    print(f"[RUN01] random seed 42: {r42.shared_mix_records}/{r42.test_records} test records "
          f"from {r42.shared_mixes}/{r42.test_mixes} mixes also in training", flush=True)

    # ==========================================================================
    # RUN04: collinearity of the PGL basis and reparameterised variants
    # ==========================================================================
    rid4, d4 = make_run_dir("RUN04", {"purpose": "collinearity and reparameterised PGL"})
    vif_rows, rep_rows = [], []
    # Condition numbers of the unscaled design matrix [F, 1] and of the standardised one
    for sd in pv.SEEDS:
        tr, va, te = pv.split(len(y_u), sd)
        F = pv.pgl_basis(Xv_u[tr], 0.9, "hyp")
        A_un = np.c_[F, np.ones(len(F))]
        F_std = (F - F.mean(0)) / F.std(0)
        cond_un = float(np.linalg.cond(A_un))
        cond_std = float(np.linalg.cond(np.c_[F_std, np.ones(len(F_std))]))
        r_scm_ab = float(np.corrcoef(F[:, 4], F[:, 5])[0, 1])
        vifs = {}
        for i, col in enumerate(pv.PGL_TERMS[:-1]):
            oth = np.delete(F, i, axis=1)
            Ao = np.c_[oth, np.ones(len(oth))]
            b = np.linalg.lstsq(Ao, F[:, i], rcond=None)[0]
            r2i = 1.0 - np.sum((F[:, i] - Ao @ b)**2) / np.sum((F[:, i] - F[:, i].mean())**2)
            vifs[col] = float(1.0 / (1.0 - r2i))
        vif_rows.append(dict(seed=sd, cond_unscaled=cond_un, cond_std=cond_std, r_scm_ab=r_scm_ab, **{f"VIF_{k}": v for k, v in vifs.items()}))
    df_vif = pd.DataFrame(vif_rows)
    df_vif.to_csv(os.path.join(d4, "collinearity_vif.csv"), index=False)

    # Variants under both protocols: PGL without Pi_ab, PGL with Pi_scm and Pi_ab replaced
    # by (BFS+FA)/C and (CA+FIA)/C, and a ridge fit on the standardised PGL basis.
    for proto in ("Random", "Grouped"):
        for sd in pv.SEEDS:
            if proto == "Random": tr, va, te = pv.split(len(y_u), sd)
            else: tr, va, te, _, _ = pv.grouped_split(df_u, sd)
            m0 = pc.PGLClip0(clip0=True).fit(Xv_u[tr], y_u[tr])
            ev0 = pc.evaluate(m0.predict, Xv_u[tr], y_u[tr], Xv_u[va], y_u[va], Xv_u[te], y_u[te])
            # Joint SCM effect, Eq. (5), at the dataset means
            ca_m = df_u["CA"].mean(); scm_m = (df_u["BFS"] + df_u["FA"]).mean()
            joint_d = float(m0.coef_[4] * ca_m / ((scm_m + ca_m)**2) - m0.coef_[5] / 400.0)
            rep_rows.append(dict(protocol=proto, seed=sd, variant="PGL_default", R2_test=ev0["R2_test"], MVR_union=ev0["MVR_union"],
                                 coef_scm=float(m0.coef_[4]), coef_ab=float(m0.coef_[5]), joint_scm_deriv=joint_d))
            Ftr = pv.pgl_basis(Xv_u[tr], 0.9); Fte = pv.pgl_basis(Xv_u[te], 0.9)
            Ftr_r1 = np.delete(Ftr, 5, axis=1); Fte_r1 = np.delete(Fte, 5, axis=1)
            A1 = np.c_[Ftr_r1, np.ones(len(Ftr_r1))]
            b1 = np.linalg.lstsq(A1, y_u[tr], rcond=None)[0]
            f_r1 = lambda Z, b=b1: np.maximum(0.0, np.c_[np.delete(pv.pgl_basis(Z, 0.9), 5, axis=1), np.ones(len(Z))] @ b)
            ev1 = pc.evaluate(f_r1, Xv_u[tr], y_u[tr], Xv_u[va], y_u[va], Xv_u[te], y_u[te])
            rep_rows.append(dict(protocol=proto, seed=sd, variant="PGL_without_Pi_ab", R2_test=ev1["R2_test"], MVR_union=ev1["MVR_union"],
                                 coef_scm=float(b1[4]), coef_ab=0.0, joint_scm_deriv=float(b1[4] * ca_m / ((scm_m + ca_m)**2))))
            def make_F_r2(idx_arr):
                F_base = pv.pgl_basis(Xv_u[idx_arr], 0.9).copy()
                C_i = np.maximum(C_u[idx_arr], 1e-9)
                scm_i = df_u["BFS"].values[idx_arr] + df_u["FA"].values[idx_arr]
                agg_i = df_u["CA"].values[idx_arr] + df_u["FIA"].values[idx_arr]
                F_base[:, 4] = scm_i / C_i
                F_base[:, 5] = agg_i / C_i
                return F_base
            Ftr_r2 = make_F_r2(tr); Fte_r2 = make_F_r2(te)
            A2 = np.c_[Ftr_r2, np.ones(len(Ftr_r2))]
            b2 = np.linalg.lstsq(A2, y_u[tr], rcond=None)[0]
            p_r2_te = np.maximum(0.0, np.c_[Fte_r2, np.ones(len(Fte_r2))] @ b2)
            # Both sign-constrained coefficients are non-negative, so MVR is zero by construction
            rep_rows.append(dict(protocol=proto, seed=sd, variant="PGL_ratios_to_cement",
                                 R2_test=pv.r2(p_r2_te, y_u[te]), MVR_union=0.0 if (b2[0]>=0 and b2[1]>=0) else np.nan,
                                 coef_scm=float(b2[4]), coef_ab=float(b2[5]), joint_scm_deriv=float(b2[4]/C_u.mean())))
            # Ridge penalty chosen by grouped five-fold CV within the training set
            best_a, best_mse = 1.0, np.inf
            gkf = GroupKFold(n_splits=5)
            muF, sdF = Ftr.mean(0), np.maximum(Ftr.std(0), 1e-9)
            Ftr_z = (Ftr - muF) / sdF; Fte_z = (Fte - muF) / sdF
            for alp in (0.01, 0.1, 1.0, 10.0, 50.0):
                mses = []
                for itr, iva in gkf.split(Ftr_z, y_u[tr], groups=keys_u[tr]):
                    rm = Ridge(alpha=alp).fit(Ftr_z[itr], y_u[tr][itr])
                    mses.append(np.mean((rm.predict(Ftr_z[iva]) - y_u[tr][iva])**2))
                if np.mean(mses) < best_mse:
                    best_mse, best_a = np.mean(mses), alp
            rm_fin = Ridge(alpha=best_a).fit(Ftr_z, y_u[tr])
            f_r3 = lambda Z, rm=rm_fin, m=muF, s=sdF: np.maximum(0.0, rm.predict((pv.pgl_basis(Z, 0.9) - m) / s))
            ev3 = pc.evaluate(f_r3, Xv_u[tr], y_u[tr], Xv_u[va], y_u[va], Xv_u[te], y_u[te])
            b3_orig = rm_fin.coef_ / sdF
            joint_d3 = float(b3_orig[4] * ca_m / ((scm_m + ca_m)**2) - b3_orig[5] / 400.0)
            rep_rows.append(dict(protocol=proto, seed=sd, variant=f"PGL_ridge(a={best_a})", R2_test=ev3["R2_test"], MVR_union=ev3["MVR_union"],
                                 coef_scm=float(b3_orig[4]), coef_ab=float(b3_orig[5]), joint_scm_deriv=joint_d3))
    df_rep = pd.DataFrame(rep_rows)
    df_rep.to_csv(os.path.join(d4, "reparam_variants.csv"), index=False)
    v42 = df_vif[df_vif.seed==42].iloc[0]
    print(f"[RUN04] random seed 42: VIF {v42.VIF_Πscm:.2f} (Pi_scm), {v42.VIF_Πab:.2f} (Pi_ab)", flush=True)

    # ==========================================================================
    # RUN05: dimensional matrix, Jacobian rank, alternative Pi constructions and w/b
    # ==========================================================================
    rid5, d5 = make_run_dir("RUN05", {"purpose": "dimensional_matrix_jacobian_wb_tref"})
    # Exponents of [M, L, T]: the seven contents (1, -3, 0), age (0, 0, 1), fc (1, -1, -2)
    dim_mat = np.array([
        [1, 1, 1, 1, 1, 1, 1, 0, 1],     # M
        [-3, -3, -3, -3, -3, -3, -3, 0, -1], # L
        [0, 0, 0, 0, 0, 0, 0, 1, -2],    # T
    ], dtype=float)
    rank_dim = int(np.linalg.matrix_rank(dim_mat))
    # Numerical Jacobian of the six mix groups with respect to the seven contents
    raw7 = np.c_[
        C_u, W_u,
        df_u["BFS"].values, df_u["FA"].values, df_u["SP"].values, df_u["CA"].values, df_u["FIA"].values
    ]
    def pi6_map(v7, mode="default"):
        C, W, B, F, S, CA, FI = v7
        scm = B + F
        if mode == "default":
            return np.array([W/C, scm/(scm+CA+1e-9), B/(scm+1e-9), S/400.0, (CA+FI)/1000.0 - scm/400.0, FI/(CA+FI+1e-9)])
        elif mode == "alt_scales":
            return np.array([W/C, scm/(scm+CA+1e-9), B/(scm+1e-9), S/300.0, (CA+FI)/900.0 - scm/300.0, FI/(CA+FI+1e-9)])
        elif mode == "ca_fia_pair":
            return np.array([W/C, scm/(scm+CA+FI+1e-9), B/(scm+1e-9), 100.0*S/(CA+FI+1e-9), CA/(FI+1e-9), FI/(CA+FI+1e-9)])
    jac_rows = []
    # First 50 records that contain both slag and fly ash
    nz_idx = np.where((df_u["BFS"].values > 0) & (df_u["FA"].values > 0))[0][:50]
    for mode in ("default", "alt_scales", "ca_fia_pair"):
        ranks, min_svs = [], []
        for idx in nz_idx:
            x0 = raw7[idx].copy()
            J = np.zeros((6, 7))
            for k in range(7):
                dk = max(1e-4 * abs(x0[k]), 1e-5)
                xp, xm = x0.copy(), x0.copy(); xp[k] += dk; xm[k] -= dk
                J[:, k] = (pi6_map(xp, mode) - pi6_map(xm, mode)) / (2 * dk)
            sv = np.linalg.svd(J, compute_uv=False)
            ranks.append(int(np.sum(sv > 1e-7)))
            min_svs.append(float(sv[-1]))
        jac_rows.append(dict(construction=mode, rank_dim_matrix=rank_dim, jac_rank_min=min(ranks),
                             jac_rank_max=max(ranks), min_sv_mean=float(np.mean(min_svs)), min_sv_min=float(np.min(min_svs))))
    pd.DataFrame(jac_rows).to_csv(os.path.join(d5, "jacobian_rank.csv"), index=False)

    # Table S7 constructions and the w/b variant, both protocols
    pi_var_rows = []
    Xc_wb = Xv_u.copy()
    Xc_wb[:, 0] = W_u / (C_u + df_u["BFS"].values + df_u["FA"].values)
    cons_map = {
        "Default": (pv.build_pi(df_u)[0].values, 0.9),
        "Alt. scales": (pv.build_pi(df_u, sp_ref=300., ab_ref=900.)[0].values, 0.9),
        "CA/FIA and FIA/(CA+FIA)": (pv.build_pi(df_u, alt_ratios=True)[0].values, 0.9),
        "tref=7d (k=0.9, 6.3d)": (pv.build_pi(df_u, t_ref=7.)[0].values, 0.9),
        "tref=7d decoupled (k=3.6, 25.2d)": (pv.build_pi(df_u, t_ref=7.)[0].values, 3.6),
        "w/b variant": (Xc_wb, 0.9),
    }
    for proto in ("Random", "Grouped"):
        for cname, (Xc, kval) in cons_map.items():
            for sd in pv.SEEDS:
                if proto == "Random": tr, va, te = pv.split(len(y_u), sd)
                else: tr, va, te, _, _ = pv.grouped_split(df_u, sd)
                m = pc.PGLClip0(k=kval, clip0=True).fit(Xc[tr], y_u[tr])
                ev = pc.evaluate(m.predict, Xc[tr], y_u[tr], Xc[va], y_u[va], Xc[te], y_u[te])
                pi_var_rows.append(dict(protocol=proto, construction=cname, seed=sd, R2_test=ev["R2_test"],
                                        RMSE_test=ev["RMSE_test"], MVR_union=ev["MVR_union"]))
    df_pi_var = pd.DataFrame(pi_var_rows)
    df_pi_var.to_csv(os.path.join(d5, "pi_variants_and_wb.csv"), index=False)
    print("[RUN05] done", flush=True)

    # ==========================================================================
    # RUN06: profile of the age parameter k
    # ==========================================================================
    rid6, d6 = make_run_dir("RUN06", {"k_grid": [0.1, 0.168, 0.2, 0.297, 0.3, 0.5, 0.7, 0.9, 1.2, 1.5, 2.0, 3.0]})
    k_rows = []
    te_wc080 = Xv_u[:, 0] > 0.80; tr_wc080 = ~te_wc080
    te_age90 = df_u["Age"].values > 90; tr_age90 = ~te_age90
    age90_mixes = set(keys_u[te_age90])
    tr_age90_disj = np.array([k not in age90_mixes for k in keys_u])
    for kval in (0.1, 0.168, 0.2, 0.297, 0.3, 0.5, 0.7, 0.9, 1.2, 1.5, 2.0, 3.0):
        # Extrapolation partitions are fixed, so PGL is fitted once per k
        m_wc = pc.PGLClip0(k=kval, clip0=True).fit(Xv_u[tr_wc080], y_u[tr_wc080])
        m_ag = pc.PGLClip0(k=kval, clip0=True).fit(Xv_u[tr_age90], y_u[tr_age90])
        m_ad = pc.PGLClip0(k=kval, clip0=True).fit(Xv_u[tr_age90_disj], y_u[tr_age90_disj])
        r2_wc = pv.r2(m_wc.predict(Xv_u[te_wc080]), y_u[te_wc080])
        r2_ag = pv.r2(m_ag.predict(Xv_u[te_age90]), y_u[te_age90])
        bias_ag = float(np.mean(m_ag.predict(Xv_u[te_age90]) - y_u[te_age90]))
        r2_ad = pv.r2(m_ad.predict(Xv_u[te_age90]), y_u[te_age90])
        bias_ad = float(np.mean(m_ad.predict(Xv_u[te_age90]) - y_u[te_age90]))
        g_plat = float((365.0/28.0) / (kval + 365.0/28.0))
        for proto in ("Random", "Grouped"):
            for sd in pv.SEEDS:
                if proto == "Random": tr, va, te = pv.split(len(y_u), sd)
                else: tr, va, te, _, _ = pv.grouped_split(df_u, sd)
                m = pc.PGLClip0(k=kval, clip0=True).fit(Xv_u[tr], y_u[tr])
                ev = pc.evaluate(m.predict, Xv_u[tr], y_u[tr], Xv_u[va], y_u[va], Xv_u[te], y_u[te])
                k_rows.append(dict(protocol=proto, k=kval, time_const_d=28*kval, seed=sd,
                                   R2_train=ev["R2_train"], R2_val=ev["R2_val"], R2_test=ev["R2_test"],
                                   MVR_union=ev["MVR_union"], Drawdown=ev["Drawdown"], Convexity=ev["Convexity"],
                                   R2_ext_wc080=r2_wc, R2_ext_age90=r2_ag, bias_ext_age90=bias_ag,
                                   R2_ext_age90_disjoint=r2_ad, bias_ext_age90_disjoint=bias_ad, g_365=g_plat))
    pd.DataFrame(k_rows).to_csv(os.path.join(d6, "k_sensitivity_full.csv"), index=False)
    print("[RUN06] done", flush=True)

    # ==========================================================================
    # RUN07: PGL without and with the output floor, PGL-exp, and the w/c at which f = 0
    # ==========================================================================
    rid7, d7 = make_run_dir("RUN07", {"variants": ["PGL_no_floor", "PGL_default", "PGL_exp"]})
    nn_rows = []
    for proto in ("Random", "Grouped"):
        for sd in pv.SEEDS:
            if proto == "Random": tr, va, te = pv.split(len(y_u), sd)
            else: tr, va, te, _, _ = pv.grouped_split(df_u, sd)
            for vname, cls in [("PGL_no_floor", lambda: pc.PGLClip0(clip0=False)),
                               ("PGL_default", lambda: pc.PGLClip0(clip0=True)),
                               ("PGL_exp", lambda: pc.PGLExp())]:
                m = cls().fit(Xv_u[tr], y_u[tr])
                ev = pc.evaluate(m.predict, Xv_u[tr], y_u[tr], Xv_u[va], y_u[va], Xv_u[te], y_u[te])
                pred_all = m.predict(Xv_u)
                pred_te = m.predict(Xv_u[te])
                # w/c sweep over 0.267-1.882 (60 points) at the age of each test record
                wc_grid = np.linspace(df_u["wc"].min(), df_u["wc"].max(), 60)
                sweep_neg = 0
                min_sweep = np.inf
                for row in Xv_u[te]:
                    M = np.tile(row, (len(wc_grid), 1)); M[:, 0] = wc_grid
                    pr = m.predict_raw(M) if hasattr(m, "predict_raw") else m.predict(M)
                    min_sweep = min(min_sweep, float(np.min(pr)))
                    if np.any(pr < 0): sweep_neg += 1
                # w/c at which the linear sum reaches zero, at 7 d and at 28 d
                crit7_in = crit28_in = 0
                if hasattr(m, "coef_") and vname != "PGL_exp":
                    c_t, c_wc = m.coef_[0], m.coef_[1]; c_int = m.coef_[-1]; rest_c = m.coef_[2:-1]
                    F_all = pv.pgl_basis(Xv_u[te], 0.9)
                    rest_val = F_all[:, 2:] @ rest_c + c_int
                    for rv in rest_val:
                        den7 = rv + c_t * ((7/28) / (0.9 + 7/28))
                        den28 = rv + c_t * (1.0 / 1.9)
                        if den7 < 0:
                            wc_star7 = -c_wc / den7
                            if 0.267 <= wc_star7 <= 1.882: crit7_in += 1
                        if den28 < 0:
                            wc_star28 = -c_wc / den28
                            if 0.267 <= wc_star28 <= 1.882: crit28_in += 1
                nn_rows.append(dict(protocol=proto, variant=vname, seed=sd, R2_test=ev["R2_test"],
                                    RMSE_test=ev["RMSE_test"], MVR_union=ev["MVR_union"], Drawdown=ev["Drawdown"],
                                    Convexity=ev["Convexity"], neg_all_uci=int((pred_all < 0).sum()),
                                    min_all_uci=float(np.min(pred_all)), neg_test=int((pred_te < 0).sum()),
                                    sweep_cross0_mixes=sweep_neg, min_sweep_raw=float(min_sweep),
                                    crit7_in_range=crit7_in, crit28_in_range=crit28_in))
    pd.DataFrame(nn_rows).to_csv(os.path.join(d7, "nonnegativity_variants.csv"), index=False)
    print("[RUN07] done", flush=True)

    # ==========================================================================
    # RUN08: Table 3, bootstrap of the PGL coefficients over training mixes (B = 1000)
    # ==========================================================================
    rid8, d8 = make_run_dir("RUN08", {"B": 1000, "seeds": [42]})
    boot_rows = []
    for proto in ("Random", "Grouped"):
        if proto == "Random": tr, _, _ = pv.split(len(y_u), 42)
        else: tr, _, _, _, _ = pv.grouped_split(df_u, 42)
        pg_fit = pc.PGLClip0(clip0=True).fit(Xv_u[tr], y_u[tr])
        tr_keys = keys_u[tr]
        uniq_tr = pd.unique(tr_keys)
        key_to_pos = {k: np.where(tr_keys == k)[0] for k in uniq_tr}
        rng = np.random.default_rng(42)
        coefs_cl, coefs_rec = [], []
        for _ in range(1000):
            # resample whole mixes
            sampled_k = uniq_tr[rng.integers(0, len(uniq_tr), len(uniq_tr))]
            idx_cl = np.concatenate([key_to_pos[k] for k in sampled_k])
            coefs_cl.append(pv.PGL().fit(Xv_u[tr][idx_cl], y_u[tr][idx_cl]).coef_)
            # resample records
            idx_rec = rng.integers(0, len(tr), len(tr))
            coefs_rec.append(pv.PGL().fit(Xv_u[tr][idx_rec], y_u[tr][idx_rec]).coef_)
        C_cl = np.array(coefs_cl); C_rec = np.array(coefs_rec)
        ca_m = df_u["CA"].mean(); scm_m = (df_u["BFS"] + df_u["FA"]).mean()
        for idx_t, tname in enumerate(pv.PGL_TERMS):
            boot_rows.append(dict(
                protocol=proto, term=tname, point_est=float(pg_fit.coef_[idx_t]),
                rec_ci_lo=float(np.quantile(C_rec[:, idx_t], 0.025)), rec_ci_hi=float(np.quantile(C_rec[:, idx_t], 0.975)),
                cl_ci_lo=float(np.quantile(C_cl[:, idx_t], 0.025)), cl_ci_hi=float(np.quantile(C_cl[:, idx_t], 0.975)),
            ))
        # interval of the joint SCM effect, Eq. (5)
        j_rec = C_rec[:, 4] * ca_m / ((scm_m + ca_m)**2) - C_rec[:, 5] / 400.0
        j_cl = C_cl[:, 4] * ca_m / ((scm_m + ca_m)**2) - C_cl[:, 5] / 400.0
        j_pt = pg_fit.coef_[4] * ca_m / ((scm_m + ca_m)**2) - pg_fit.coef_[5] / 400.0
        boot_rows.append(dict(
            protocol=proto, term="Joint_SCM_Eq5", point_est=float(j_pt),
            rec_ci_lo=float(np.quantile(j_rec, 0.025)), rec_ci_hi=float(np.quantile(j_rec, 0.975)),
            cl_ci_lo=float(np.quantile(j_cl, 0.025)), cl_ci_hi=float(np.quantile(j_cl, 0.975)),
        ))
    pd.DataFrame(boot_rows).to_csv(os.path.join(d8, "table3_cluster_bootstrap.csv"), index=False)
    print("[RUN08] done", flush=True)

    # ==========================================================================
    # RUN09: bounded PCC-1 for the ten random-split models and the step sensitivity
    # RUN17: the archived V0-V3 fronts re-evaluated with bounded differences
    # ==========================================================================
    rid9, d9 = make_run_dir("RUN09", {"steps": [0.005, 0.01, 0.02, 0.05], "fixed_step": [0.01, 1/28.0]})
    pcc_rows, step_rows = [], []
    for sd in pv.SEEDS:
        tr, va, te = pv.split(len(y_u), sd)
        preds = {
            "PGL": pc.PGLClip0(clip0=True).fit(Xv_u[tr], y_u[tr]).predict,
            "DCSR": pv.run_pred(runs_v39[("main", "DCSR", sd)]),
            "SR-uncon": pv.run_pred(runs_v39[("main", "SR-uncon", sd)]),
        }
        for mdl in ["RF", "GB", "SVR", "MLP", "RF-mono", "HGB", "HGB-mono"]:
            preds[mdl] = pv.fit_predict(mdl, Xv_u[tr], y_u[tr], sd)[1]
        for mdl, fn in preds.items():
            ev_new = pc.evaluate(fn, Xv_u[tr], y_u[tr], Xv_u[va], y_u[va], Xv_u[te], y_u[te], mix_keys_te=keys_u[te])
            # plain central differences without the age bound (Table S14)
            rates_old, w_old, ei_old = pv.mvr(fn, Xv_u[te], pv.PI_NAMES, pv.MONOTONE, h=0.02)
            pcc_rows.append(dict(Model=mdl, Seed=sd, **ev_new, old_MVR_wc=rates_old["wc"], old_MVR_t=rates_old["t"],
                                 old_MVR_max=w_old, old_MVR_union=ei_old))
            for h_val, slab in [(0.005, "0.5%"), (0.01, "1%"), (0.02, "2%"), (0.05, "5%"), (None, "Fixed")]:
                hh = pv._fixed_hh() if h_val is None else None
                r_b = pc.pcc1_bounded(fn, Xv_u[te], h=(h_val or 0.02), hh=hh, mix_keys_arr=keys_u[te])
                _, w_o, ei_o = pv.mvr(fn, Xv_u[te], pv.PI_NAMES, pv.MONOTONE, h=(h_val or 0.02), hh=hh)
                step_rows.append(dict(Model=mdl, Seed=sd, step=slab,
                                      bounded_MVR_union=r_b["MVR_union"], bounded_MVR_max=r_b["MVR_max"],
                                      bounded_MVR_wc=r_b["MVR_wc"], bounded_MVR_t=r_b["MVR_t"],
                                      nonfin_any=r_b["nonfin_any"], adj_t=r_b["adj_t"], below_lb_t=r_b["below_lb_t"],
                                      mix_MVR_union=r_b["mix_MVR_union"],
                                      old_MVR_max=w_o, old_MVR_union=ei_o))
    pd.DataFrame(pcc_rows).to_csv(os.path.join(d9, "pcc1_bounded_random5.csv"), index=False)
    pd.DataFrame(step_rows).to_csv(os.path.join(d9, "step_sensitivity_all10.csv"), index=False)

    rid17, d17 = make_run_dir("RUN17", {"archive": "v39_ablation_V0_V3"})
    abl_rows = []
    CFG = {"V0": (False, False), "V1": (True, False), "V2": (False, True), "V3": (True, True)}
    for sd in pv.SEEDS:
        tr, va, te = pv.split(len(y_u), sd)
        for vn, (use_pi, _) in CFG.items():
            Xs, nmv = (Xv_u, pv.PI_NAMES) if use_pi else (rawX_u, pv.RAW_NAMES)
            cons = pv.MONOTONE if use_pi else pv.RAW_MONO
            lbs = {"wc": 1e-9, "t": 1/28.0} if use_pi else {"wc": 1e-9, "Age": 1.0}
            rec = runs_v39[("ablation", vn, sd)]
            f = pv.run_pred(rec)
            p1 = pc.pcc1_bounded(f, Xs[te], nm=nmv, cons=cons, lbs=lbs)
            dd, dd_v, dd_inv = pc.pcc2_drawdown(f, Xs[te], nm=nmv, tn="t" if use_pi else "Age",
                                                t_range=None if use_pi else (1.0, 365.0))
            adm_u = sum(pc.pcc1_bounded(pv.run_pred(rec, e["complexity"]), Xs[te], nm=nmv, cons=cons, lbs=lbs)["MVR_union"] == 0 for e in rec["front"])
            abl_rows.append(dict(Variant=vn, Seed=sd, R2_test=pv.r2(f(Xs[te]), y_u[te]),
                                 RMSE_test=pv.rmse(f(Xs[te]), y_u[te]),
                                 MVR_union=p1["MVR_union"], MVR_max=p1["MVR_max"], nonfin_any=p1["nonfin_any"],
                                 Drawdown=dd, Complexity=rec["selected_complexity"],
                                 FrontSize=len(rec["front"]), FrontAdmissible=adm_u / max(len(rec["front"]), 1)))
    pd.DataFrame(abl_rows).to_csv(os.path.join(d17, "ablation_bounded.csv"), index=False)
    print("[RUN09, RUN17] done", flush=True)

    # ==========================================================================
    # RUN10: late-age curvature of the data and PCC-3 by binder group and window start
    # ==========================================================================
    rid10, d10 = make_run_dir("RUN10", {"scm_strata": ["No_SCM", "FA_only", "BFS_only", "Both_SCM"], "conv_starts": [28, 56, 91]})
    bfs_a, fa_a = df_u["BFS"].values, df_u["FA"].values
    strata = np.where((bfs_a == 0) & (fa_a == 0), "No_SCM",
             np.where((bfs_a == 0) & (fa_a > 0), "FA_only",
             np.where((bfs_a > 0) & (fa_a == 0), "BFS_only", "Both_SCM")))
    # Mixes tested at three or more ages from 28 d on, repeated tests averaged
    obs_rows = []
    df_obs = df_u.copy(); df_obs["mix"] = keys_u; df_obs["stratum"] = strata
    df_28 = df_obs[df_obs["Age"] >= 28].groupby(["mix", "Age", "stratum"], as_index=False)["fc"].mean()
    for mk, grp in df_28.groupby("mix"):
        g = grp.sort_values("Age")
        if len(g) >= 3:
            ages = g["Age"].values; fcs = g["fc"].values; st = g["stratum"].iloc[0]
            # second divided difference over three consecutive (unequally spaced) ages
            for i in range(len(ages) - 2):
                s1 = (fcs[i+1] - fcs[i]) / (ages[i+1] - ages[i])
                s2 = (fcs[i+2] - fcs[i+1]) / (ages[i+2] - ages[i+1])
                d2_est = 2.0 * (s2 - s1) / (ages[i+2] - ages[i])
                obs_rows.append(dict(mix=mk, stratum=st, t0=ages[i], t1=ages[i+1], t2=ages[i+2],
                                     rate1=s1, rate2=s2, d2_est=d2_est, positive_d2=int(d2_est > 0)))
    pd.DataFrame(obs_rows).to_csv(os.path.join(d10, "observed_late_age_curvature.csv"), index=False)

    conv_rows = []
    for sd in pv.SEEDS:
        tr, va, te = pv.split(len(y_u), sd)
        st_te = strata[te]
        preds = {"PGL": pc.PGLClip0(clip0=True).fit(Xv_u[tr], y_u[tr]).predict}
        for mdl in ["RF", "GB", "SVR", "MLP", "RF-mono", "HGB", "HGB-mono"]:
            preds[mdl] = pv.fit_predict(mdl, Xv_u[tr], y_u[tr], sd)[1]
        for mdl, fn in preds.items():
            for start_d in (28, 56, 91):
                for st_name in ("ALL", "No_SCM", "FA_only", "BFS_only", "Both_SCM"):
                    Xsub = Xv_u[te] if st_name == "ALL" else Xv_u[te][st_te == st_name]
                    if len(Xsub) == 0: continue
                    cv_val, v_c, inv_c = pc.pcc3_convexity(fn, Xsub, t_range=(start_d / 28.0, 365.0 / 28.0))
                    conv_rows.append(dict(Model=mdl, Seed=sd, start_day=start_d, stratum=st_name, n=len(Xsub), Convexity=cv_val))
    pd.DataFrame(conv_rows).to_csv(os.path.join(d10, "pcc3_scm_stratified.csv"), index=False)
    print("[RUN10] done", flush=True)

    # ==========================================================================
    # RUN11: PCC-5 examples and the audit of Eq. (8) of the published formula
    # ==========================================================================
    rid11, d11 = make_run_dir("RUN11", {"equation": 8, "source_doi": published_eq8.SOURCE_DOI, "standardisation": "Table 4 as printed"})
    dims = {
        "c_int": (1, -1, -2), "c_t": (1, -1, -2), "c_wc": (1, -1, -2),
        "c_slag": (1, -1, -2), "c_sp": (1, -1, -2), "c_scm": (1, -1, -2),
        "c_ab": (1, -1, -2), "c_sand": (1, -1, -2),
        "wc": pc.DIM_ZERO, "tau": pc.DIM_ZERO, "Pi_slag": pc.DIM_ZERO, "Pi_sp": pc.DIM_ZERO,
        "Pi_scm": pc.DIM_ZERO, "Pi_ab": pc.DIM_ZERO, "Pi_sand": pc.DIM_ZERO,
        "BFS": (1, -3, 0), "FA": (1, -3, 0), "SP": (1, -3, 0), "CA": (1, -3, 0), "FIA": (1, -3, 0),
        "Age": (0, 0, 1), "k": pc.DIM_ZERO, "a_scale": (1, -1, -2), "b_scale": (1, -1, -2), "const_dimless": pc.DIM_ZERO
    }
    pcc5_cases = [
        ("PGL", "c_int + c_t*(tau/(k+tau)) + c_wc*(1/wc) + c_slag*Pi_slag + c_sp*Pi_sp + c_scm*Pi_scm + c_ab*Pi_ab + c_sand*Pi_sand", False),
        ("DCSR_C9", "b_scale + a_scale*Pi_scm + a_scale*ln(tau) + a_scale*(1/wc)", False),
        ("DCSR_C12", "b_scale + a_scale*((1/(1/tau + 3.372))/(Pi_ab*wc))", False),
        ("Raw_violation_ex", "c_int + c_wc*(1/wc) + BFS + ln(Age)", False),
        ("Constructed_sin_raw_age", "c_int + c_t*sin(Age)", False),
        ("Published_Eq8_standardised", "0.1263 - 0.3775*zw", True),
    ]
    pcc5_res = []
    for cname, expr, is_std in pcc5_cases:
        au = pc.dim_audit(expr, dims, standardised_inputs=is_std)
        pcc5_res.append(dict(case=cname, applicable=au["applicable"], n_terms=au.get("n_terms", 0),
                             n_pass=au.get("n_pass", 0), pcc5_rate=au["pcc5_rate"], detail=json.dumps(au.get("terms", []))))
    pd.DataFrame(pcc5_res).to_csv(os.path.join(d11, "pcc5_examples.csv"), index=False)

    summary, _ = published_eq8.audit()
    with open(os.path.join(d11, "table6_recomputed.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[RUN11] Eq. (8): drawdown {summary['drawdown_MPa']:.2f} MPa", flush=True)

    # ==========================================================================
    # RUN13: extrapolation regions, the 2x2 cells and the mix-disjoint test beyond 90 d
    # ==========================================================================
    rid13, d13 = make_run_dir("RUN13", {"extrap_thresholds": {"wc": 0.80, "age": 90}})
    ext_rows = []
    te_wc = Xv_u[:, 0] > 0.80; te_ag = df_u["Age"].values > 90
    scen_masks = {
        "wc_gt_0.80_all": (~te_wc, te_wc),
        "age_gt_90_all": (~te_ag, te_ag),
        "wc_only_excl_age90": (~(te_wc | te_ag), te_wc & (~te_ag)),
        "age_only_excl_wc080": (~(te_wc | te_ag), te_ag & (~te_wc)),
        "intersection_both": (~(te_wc | te_ag), te_wc & te_ag),
        "age_gt_90_mix_disjoint": (tr_age90_disj, te_ag),
    }
    for sname, (tr_m, te_m) in scen_masks.items():
        tr_i, te_i = np.where(tr_m)[0], np.where(te_m)[0]
        sh_m = len(set(keys_u[tr_i]) & set(keys_u[te_i]))
        for mdl in ["PGL", "PGL-lntau", "RF", "GB", "SVR", "MLP-light", "MLP", "RF-mono", "HGB", "HGB-mono"]:
            for sd in pv.SEEDS:
                if mdl == "PGL": fn = pc.PGLClip0(clip0=True).fit(Xv_u[tr_i], y_u[tr_i]).predict
                elif mdl == "PGL-lntau": fn = pc.PGLClip0(age="log", clip0=True).fit(Xv_u[tr_i], y_u[tr_i]).predict
                else: fn = pv.fit_predict(mdl, Xv_u[tr_i], y_u[tr_i], sd)[1]
                p = fn(Xv_u[te_i])
                ext_rows.append(dict(scenario=sname, Model=mdl, Seed=sd, n_train=len(tr_i), n_test=len(te_i),
                                     n_test_mixes=len(set(keys_u[te_i])), shared_mixes=sh_m,
                                     y_mean=float(y_u[te_i].mean()), y_sd=float(y_u[te_i].std()),
                                     R2=pv.r2(p, y_u[te_i]), RMSE=pv.rmse(p, y_u[te_i]),
                                     MAE=pv.mae(p, y_u[te_i]), Bias=float(np.mean(p - y_u[te_i]))))
    pd.DataFrame(ext_rows).to_csv(os.path.join(d13, "extrap_full_stats.csv"), index=False)
    print("[RUN13] done", flush=True)

    # ==========================================================================
    # RUN14: refit on the Guangxi data, both protocols
    # ==========================================================================
    rid14, d14 = make_run_dir("RUN14", {"ext_doi": "10.17632/zrsbhndz9f.1"})
    # mixes shared by the two datasets, compared on the six common mix variables
    common_cols = ["wc", "BFS", "FA", "SP", "CA", "FIA"]
    uk6 = df_u[common_cols].round(3).astype(str).agg("|".join, axis=1)
    ek6 = df_e[common_cols].round(3).astype(str).agg("|".join, axis=1)
    overlap_6 = len(set(uk6) & set(ek6))
    gx_rows = []
    for proto in ("Random", "Grouped"):
        for sd in pv.SEEDS:
            if proto == "Random": tr, va, te = pv.split(len(y_e), sd)
            else: tr, va, te, _, _ = pv.grouped_split(df_e, sd)
            for mdl in ["PGL", "RF", "GB", "SVR", "MLP-light", "MLP", "RF-mono", "HGB", "HGB-mono"]:
                fn = pc.PGLClip0(clip0=True).fit(Xv_e[tr], y_e[tr]).predict if mdl == "PGL" else pv.fit_predict(mdl, Xv_e[tr], y_e[tr], sd)[1]
                p1 = pc.pcc1_bounded(fn, Xv_e[te], mix_keys_arr=keys_e[te], lbs={"wc": 1e-9, "t": 7.0/28.0})
                dd, dd_v, dd_inv = pc.pcc2_drawdown(fn, Xv_e[te], t_range=(7.0/28.0, 1.0))
                pe = fn(Xv_e[te])
                gx_rows.append(dict(protocol=proto, Model=mdl, Seed=sd, overlap_uci_6=overlap_6,
                                    R2_test=pv.r2(pe, y_e[te]), RMSE_test=pv.rmse(pe, y_e[te]),
                                    MAE_test=pv.mae(pe, y_e[te]), Drawdown=dd, **p1))
    pd.DataFrame(gx_rows).to_csv(os.path.join(d14, "external_bounded.csv"), index=False)
    print(f"[RUN14] mixes shared with UCI: {overlap_6}", flush=True)

    # ==========================================================================
    # RUN15: PGL, HGB-mono and GB - model size, training time, age steps, error by strength band
    # ==========================================================================
    rid15, d15 = make_run_dir("RUN15", {"models": ["PGL", "HGB-mono", "GB"]})
    comp_rows = []
    ts_80 = np.linspace(1.0, 365.0 / 28.0, 80)
    for proto in ("Random", "Grouped"):
        for sd in pv.SEEDS:
            if proto == "Random": tr, va, te = pv.split(len(y_u), sd)
            else: tr, va, te, _, _ = pv.grouped_split(df_u, sd)
            for mdl in ["PGL", "HGB-mono", "GB"]:
                t0 = time.perf_counter()
                m_obj = pc.PGLClip0(clip0=True).fit(Xv_u[tr], y_u[tr]) if mdl == "PGL" else pv.fit_predict(mdl, Xv_u[tr], y_u[tr], sd)[0]
                t_train = time.perf_counter() - t0
                t1 = time.perf_counter()
                pe = m_obj.predict(Xv_u[te])
                t_pred = time.perf_counter() - t1
                # rises of the tree predictions between adjacent points of the 80-point late-age
                # sweep (28-365 d). PGL is continuous in age, so no steps are counted for it.
                step_counts, step_heights = [], []
                for row in Xv_u[te]:
                    Mx = np.tile(row, (80, 1)); Mx[:, 6] = ts_80
                    f80 = m_obj.predict(Mx)
                    df80 = np.diff(f80)
                    jumps = df80[df80 > 1e-4] if mdl in ("HGB-mono", "GB") else np.array([])
                    step_counts.append(len(jumps))
                    if len(jumps): step_heights.extend(jumps.tolist())
                # strength bands < 25, 25-50 and > 50 MPa
                rmse_lo = pv.rmse(pe[y_u[te] < 25], y_u[te][y_u[te] < 25])
                rmse_mid = pv.rmse(pe[(y_u[te] >= 25) & (y_u[te] <= 50)], y_u[te][(y_u[te] >= 25) & (y_u[te] <= 50)])
                rmse_hi = pv.rmse(pe[y_u[te] > 50], y_u[te][y_u[te] > 50])
                if mdl == "PGL":
                    n_leaves = 8
                elif mdl == "GB":
                    n_leaves = int(sum(t.tree_.node_count for t in m_obj.estimators_.ravel()))
                else:
                    n_leaves = int(sum(t[0].nodes.shape[0] for t in m_obj._predictors))
                comp_rows.append(dict(
                    protocol=proto, Model=mdl, Seed=sd, train_sec=t_train, pred_sec=t_pred, n_params_or_nodes=n_leaves,
                    mean_steps_per_mix=float(np.mean(step_counts)),
                    step_height_median=float(np.median(step_heights)) if step_heights else 0.0,
                    step_height_p95=float(np.quantile(step_heights, 0.95)) if step_heights else 0.0,
                    step_height_max=float(np.max(step_heights)) if step_heights else 0.0,
                    RMSE_lt25=rmse_lo, RMSE_25_50=rmse_mid, RMSE_gt50=rmse_hi
                ))
    pd.DataFrame(comp_rows).to_csv(os.path.join(d15, "pgl_vs_hgbmono_4d.csv"), index=False)
    print("[RUN15] done", flush=True)

    # ==========================================================================
    # RUN16: inverse design on grouped seed 42 (fc at 28 d >= 40 MPa, minimum cement)
    # ==========================================================================
    rid16, d16 = make_run_dir("RUN16", {"target_fc_28d": 40.0, "objective": "min_Cement", "n_pool": 100000, "seed": 42})
    tr_g, va_g, te_g, _, _ = pv.grouped_split(df_u, 42)
    # decision variables C, W, BFS, FA, SP, CA, FIA at 28 d
    R7_all = np.c_[C_u, W_u, df_u["BFS"].values, df_u["FA"].values, df_u["SP"].values, df_u["CA"].values, df_u["FIA"].values]
    R7_tr = R7_all[tr_g]
    bounds7 = [(float(R7_tr[:, i].min()), float(R7_tr[:, i].max())) for i in range(7)]
    mass_lo, mass_hi = float(R7_tr.sum(1).min()), float(R7_tr.sum(1).max())
    # applicability domain: mean standardised distance of a candidate to the five nearest
    # training records, threshold = 95th percentile over the training records of the mean
    # distance to their four nearest other training records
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

    rng_opt = np.random.default_rng(42)
    # 1e5 candidates drawn uniformly within the training ranges, kept if the total mass is in range
    pool = np.column_stack([rng_opt.uniform(lo, hi, 100000) for lo, hi in bounds7])
    pool_mass = pool.sum(1)
    pool = pool[(pool_mass >= mass_lo) & (pool_mass <= mass_hi)]
    pool_pi = raw7_to_pi(pool)
    pool_dists = nn5.kneighbors((pool - mu7) / sd7)[0].mean(1)
    in_ad = pool_dists <= ad_thresh

    opt_rows = []
    for ad_mode, mask_ad in [("No_AD", np.ones(len(pool), dtype=bool)), ("With_AD", in_ad)]:
        sub_pool = pool[mask_ad]; sub_pi = pool_pi[mask_ad]
        for mdl, fn in opt_models.items():
            preds_pool = fn(sub_pi)
            # local derivative with respect to w/c at each candidate (PCC-1 screen)
            p1_pool = pc.bounded_dirs(fn, sub_pi, pv.PI_NAMES, [("wc", -1)], np.array([0.02 * (Xv_u[:, 0].max() - Xv_u[:, 0].min())]*7), lbs={"wc": 1e-9, "t": 1/28.0})
            viol_wc_mask = p1_pool[0]["wc"]
            for screen_mode in ("Unscreened", "PCC_Screened"):
                feas = (preds_pool >= 40.0) if screen_mode == "Unscreened" else ((preds_pool >= 40.0) & (~viol_wc_mask))
                if not np.any(feas):
                    opt_rows.append(dict(ad_mode=ad_mode, Model=mdl, screen_mode=screen_mode, feasible=False))
                    continue
                cand_idx = np.where(feas)[0]
                best_i = cand_idx[int(np.argmin(sub_pool[cand_idx, 0]))]
                x_best = sub_pool[best_i]; pi_best = sub_pi[best_i:best_i+1]
                is_viol_loc = bool(viol_wc_mask[best_i])
                # predictions of all models and the three nearest 28 d records
                cross = {f"pred_{m2}": float(fn2(pi_best)[0]) for m2, fn2 in opt_models.items()}
                _, idx_nn3 = nn3_all.kneighbors(((x_best - mu7) / sd7).reshape(1, -1))
                nn3_fc = df_28_only.iloc[idx_nn3[0]]["fc"].values
                opt_rows.append(dict(
                    ad_mode=ad_mode, Model=mdl, screen_mode=screen_mode, feasible=True,
                    C=float(x_best[0]), W=float(x_best[1]), wc=float(x_best[1]/x_best[0]),
                    BFS=float(x_best[2]), FA=float(x_best[3]), SP=float(x_best[4]),
                    CA=float(x_best[5]), FIA=float(x_best[6]),
                    in_local_abrams_viol=is_viol_loc,
                    nn3_obs_28d_fc=";".join(f"{v:.2f}" for v in nn3_fc),
                    nn3_mean_fc=float(np.mean(nn3_fc)),
                    **cross
                ))
    pd.DataFrame(opt_rows).to_csv(os.path.join(d16, "mix_optimisation_demo.csv"), index=False)
    print(f"[RUN16] done, total {time.time()-t_start:.1f} s", flush=True)


if __name__ == "__main__":
    main()
