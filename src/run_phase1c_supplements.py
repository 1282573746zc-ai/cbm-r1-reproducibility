# -*- coding: utf-8 -*-
"""Follow-up analyses on the archived runs: Guangxi data without additives (RUN14b),
extrapolation intervals (RUN13b), Holm adjustment (RUN03b), dense DCSR sweeps (RUN12b),
the Eq. (8) singularity detail (RUN11b) and inverse-design diagnostics (RUN16b)."""
import glob
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

import physics_v40_all as pv
import physics_v41_core as pc
import published_eq8
import study_paths

BASE = pc.WORK_DIR
RAW_GX = study_paths.GX_RAW
R = pc.RUN_ROOT
STAMP = "20261126"


def makedir(tag):
    d = os.path.join(R, f"{tag}-v41-{STAMP}")
    os.makedirs(d, exist_ok=True)
    return d


def holm_bonferroni(pvals):
    # Holm adjusted p-values, returned in the input order
    p = np.asarray(pvals, float)
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n, float)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, max(prev, (n - rank) * p[idx]))
        adj[idx] = val
        prev = val
    return adj


def main():
    t0 = time.time()
    df_u = pv.load_data(pc.DATA_UCI)
    _d1030 = pd.read_excel(str(study_paths.UCI_RAW))
    C_u = _d1030.iloc[:, 0].values.astype(float)
    W_u = _d1030.iloc[:, 3].values.astype(float)
    X_u, y_u = pv.build_pi(df_u)
    Xv_u = X_u.values
    keys_u = pv.mix_keys(df_u)

    # ==========================================================================
    # RUN14b: Guangxi refit without the records that contain an accelerator or silica fume
    # ==========================================================================
    d14b = makedir("RUN14b")
    raw_gx = pd.read_excel(RAW_GX, sheet_name="抗压强度")
    m_acc = raw_gx["Accelerating_Agent"].fillna(0).astype(float) > 0
    m_sf = raw_gx["Silica_Fume"].fillna(0).astype(float) > 0
    m_excl = m_acc | m_sf
    m_both = m_acc & m_sf
    df_gx_sub_raw = raw_gx.loc[~m_excl].copy()

    # the modelling table has the same row order as the source sheet
    df_e_full = pv.load_data(pc.DATA_EXT)
    assert len(raw_gx) == len(df_e_full), f"{len(raw_gx)} vs {len(df_e_full)}"
    assert np.allclose(raw_gx["Strength"].astype(float).values, df_e_full["fc"].values, atol=1e-9)
    df_e_clean = df_e_full.loc[~m_excl.values].reset_index(drop=True)
    X_ec, y_ec = pv.build_pi(df_e_clean)
    Xv_ec = X_ec.values
    keys_ec = pv.mix_keys(df_e_clean)

    df_e_orig_dedup = df_e_full.drop_duplicates().reset_index(drop=True)
    df_e_clean_dedup = df_e_clean.drop_duplicates().reset_index(drop=True)

    gx_meta = dict(
        n_raw_total=int(len(raw_gx)),
        n_accel_gt0=int(m_acc.sum()),
        n_silica_fume_gt0=int(m_sf.sum()),
        n_both_gt0=int(m_both.sum()),
        n_union_excluded=int(m_excl.sum()),
        n_remaining_raw=int(len(df_e_clean)),
        n_remaining_dedup=int(len(df_e_clean_dedup)),
        n_full_dedup=int(len(df_e_orig_dedup)),
        n_mixes_full=int(len(np.unique(pv.mix_keys(df_e_full)))),
        n_mixes_remaining=int(len(np.unique(keys_ec))),
    )
    print("[RUN14b]", gx_meta, flush=True)

    r14_full = pd.read_csv(sorted(glob.glob(os.path.join(R, "RUN14-*/external_bounded.csv")))[-1])
    rows14b = []
    for proto in ("Random", "Grouped"):
        for sd in pv.SEEDS:
            if proto == "Random":
                tr, va, te = pv.split(len(y_ec), sd)
            else:
                tr, va, te, _, _ = pv.grouped_split(df_e_clean, sd)
            for mdl in ["PGL", "RF", "GB", "SVR", "MLP-light", "MLP", "RF-mono", "HGB", "HGB-mono"]:
                fn = pc.PGLClip0(clip0=True).fit(Xv_ec[tr], y_ec[tr]).predict if mdl == "PGL" else pv.fit_predict(mdl, Xv_ec[tr], y_ec[tr], sd)[1]
                p1 = pc.pcc1_bounded(fn, Xv_ec[te], mix_keys_arr=keys_ec[te], lbs={"wc": 1e-9, "t": 7.0/28.0})
                dd, _, _ = pc.pcc2_drawdown(fn, Xv_ec[te], t_range=(7.0/28.0, 1.0))
                pe = fn(Xv_ec[te])
                rows14b.append(dict(protocol=proto, Model=mdl, Seed=sd, R2_test=pv.r2(pe, y_ec[te]), RMSE_test=pv.rmse(pe, y_ec[te]), Drawdown=dd, **p1))
    df14b = pd.DataFrame(rows14b)
    df14b.to_csv(os.path.join(d14b, "guangxi_clean_sensitivity.csv"), index=False)

    comp14 = []
    for proto in ("Grouped", "Random"):
        f_m = r14_full[r14_full.protocol == proto].groupby("Model")[["R2_test", "RMSE_test", "MVR_union", "Drawdown"]].mean()
        c_m = df14b[df14b.protocol == proto].groupby("Model")[["R2_test", "RMSE_test", "MVR_union", "Drawdown"]].mean()
        for mdl in f_m.index:
            comp14.append(dict(
                protocol=proto, Model=mdl,
                full_R2=f_m.loc[mdl, "R2_test"], clean_R2=c_m.loc[mdl, "R2_test"],
                delta_R2=c_m.loc[mdl, "R2_test"] - f_m.loc[mdl, "R2_test"],
                full_MVRu=f_m.loc[mdl, "MVR_union"], clean_MVRu=c_m.loc[mdl, "MVR_union"],
                delta_MVRu=c_m.loc[mdl, "MVR_union"] - f_m.loc[mdl, "MVR_union"],
                clean_RMSE=c_m.loc[mdl, "RMSE_test"],
            ))
    df_c14 = pd.DataFrame(comp14)
    df_c14.to_csv(os.path.join(d14b, "guangxi_full_vs_clean_summary.csv"), index=False)
    gx_meta["max_abs_delta_R2_all"] = float(df_c14["delta_R2"].abs().max())
    gx_meta["max_abs_delta_R2_grouped"] = float(df_c14[df_c14.protocol == "Grouped"]["delta_R2"].abs().max())
    json.dump(gx_meta, open(os.path.join(d14b, "guangxi_clean_meta.json"), "w", encoding="utf-8"), indent=2)
    print(f"[RUN14b] largest change in R2: {gx_meta['max_abs_delta_R2_all']:.4f}", flush=True)

    # ==========================================================================
    # RUN13b: mix bootstrap intervals for the extrapolation regions (B = 2000)
    # ==========================================================================
    d13b = makedir("RUN13b")
    m_wc = Xv_u[:, 0] > 0.80
    m_ag = df_u["Age"].values > 90
    ag_keys = set(keys_u[m_ag])
    m_ag_mix_tr = np.array([k not in ag_keys for k in keys_u], dtype=bool)
    scens = [
        ("wc_gt_0.80_all", np.where(~m_wc)[0], np.where(m_wc)[0]),
        ("age_gt_90_all", np.where(~m_ag)[0], np.where(m_ag)[0]),
        ("age_gt_90_mix_disjoint", np.where(m_ag_mix_tr)[0], np.where(m_ag)[0]),
    ]
    mdls13 = ["PGL", "PGL-lntau", "HGB-mono", "GB", "HGB", "RF", "SVR", "RF-mono", "MLP", "MLP-light"]
    rng_b = np.random.default_rng(42)
    rows13b = []
    for sname, tr, te in scens:
        te_k = keys_u[te]
        uk = pd.unique(te_k)
        k2p = {k: np.where(te_k == k)[0] for k in uk}
        y_te = y_u[te]
        # the same 2000 resamples of test mixes are used for every model
        boot_idx = [np.concatenate([k2p[k] for k in uk[rng_b.integers(0, len(uk), len(uk))]]) for _ in range(2000)]
        for mdl in mdls13:
            seed_preds = []
            seed_r2s = []
            for sd in pv.SEEDS:
                if mdl in ("PGL", "PGL-lntau"):
                    fn = pc.PGLClip0(age=("hyp" if mdl == "PGL" else "log"), clip0=True).fit(Xv_u[tr], y_u[tr]).predict
                else:
                    fn = pv.fit_predict(mdl, Xv_u[tr], y_u[tr], sd)[1]
                pe = fn(Xv_u[te])
                seed_preds.append(pe)
                seed_r2s.append(pv.r2(pe, y_te))
            mean_pred = np.mean(seed_preds, axis=0)
            r2_b = [pv.r2(mean_pred[ib], y_te[ib]) for ib in boot_idx]
            rmse_b = [pv.rmse(mean_pred[ib], y_te[ib]) for ib in boot_idx]
            rows13b.append(dict(
                scenario=sname, Model=mdl, n_test=len(te), n_mixes=len(uk),
                R2_seed_mean=float(np.mean(seed_r2s)), R2_seed_sd=float(np.std(seed_r2s, ddof=1)),
                R2_ens_pt=pv.r2(mean_pred, y_te),
                R2_cl_lo=float(np.quantile(r2_b, 0.025)), R2_cl_hi=float(np.quantile(r2_b, 0.975)),
                RMSE_ens_pt=pv.rmse(mean_pred, y_te),
                RMSE_cl_lo=float(np.quantile(rmse_b, 0.025)), RMSE_cl_hi=float(np.quantile(rmse_b, 0.975)),
            ))
    df13b = pd.DataFrame(rows13b)
    df13b.to_csv(os.path.join(d13b, "extrap_cluster_ci.csv"), index=False)
    print("[RUN13b] done", flush=True)

    # ==========================================================================
    # RUN03b: Holm adjustment and the mean test-to-training ratio of the grouped splits
    # ==========================================================================
    d03b = makedir("RUN03b")
    s30 = pd.read_csv(sorted(glob.glob(os.path.join(R, "RUN03-*/thirty_splits_bounded.csv")))[-1])
    nb = pd.read_csv(sorted(glob.glob(os.path.join(R, "RUN03-*/nadeau_bengio_and_effect_sizes.csv")))[-1])
    g_ratios = s30[s30.protocol == "Grouped"].drop_duplicates("Seed")[["Seed", "n_train", "n_test"]]
    g_ratios["ratio"] = g_ratios["n_test"] / g_ratios["n_train"]
    # family of 14 comparisons with PGL (R2 and MVR_union) within each protocol
    nb_adj = nb.copy()
    nb_adj["nb_p_holm_family14"] = np.nan
    nb_adj["nb_p_holm_all10pairs"] = np.nan
    for proto in ("Grouped", "Random"):
        m_all = nb_adj.protocol == proto
        nb_adj.loc[m_all, "nb_p_holm_all10pairs"] = holm_bonferroni(nb_adj.loc[m_all, "nb_p"].values)
        m_pgl = m_all & nb_adj.comparison.str.startswith("PGL vs ")
        nb_adj.loc[m_pgl, "nb_p_holm_family14"] = holm_bonferroni(nb_adj.loc[m_pgl, "nb_p"].values)
    nb_adj.to_csv(os.path.join(d03b, "nadeau_bengio_holm.csv"), index=False)
    json.dump(dict(
        grouped_mean_n_train=float(g_ratios.n_train.mean()),
        grouped_mean_n_test=float(g_ratios.n_test.mean()),
        grouped_mean_ratio=float(g_ratios.ratio.mean()),
        grouped_ratio_min=float(g_ratios.ratio.min()),
        grouped_ratio_max=float(g_ratios.ratio.max()),
    ), open(os.path.join(d03b, "grouped_ratio_check.json"), "w", encoding="utf-8"), indent=2)
    print("[RUN03b] done", flush=True)

    # ==========================================================================
    # RUN12b: age drawdown of the selected DCSR member of grouped seed 7, and 2000-point
    # sweeps of the compact (C <= 12) and selected members of all ten fronts
    # ==========================================================================
    d12b = makedir("RUN12b")
    gp2_dir = sorted(glob.glob(os.path.join(R, "RUN02-*/gp_grouped_runs")))[-1]
    rec_g7 = json.load(open(os.path.join(gp2_dir, "grouped_DCSR_7.json"), encoding="utf-8"))
    fn_g7 = pv.run_pred(rec_g7)
    _, _, te_g7, _, _ = pv.grouped_split(df_u, 7)
    ts80 = np.linspace(1.0 / 28.0, 365.0 / 28.0, 80)
    worst_dd = 0.0; worst_info = {}
    for idx_te in te_g7:
        row = Xv_u[idx_te]
        Mx = np.tile(row, (80, 1)); Mx[:, 6] = ts80
        f80 = fn_g7(Mx)
        dds = np.maximum.accumulate(f80) - f80
        if np.max(dds) > worst_dd:
            worst_dd = float(np.max(dds))
            pk_i = int(np.argmax(f80[:int(np.argmax(dds))+1]))
            tr_i = int(np.argmax(dds))
            worst_info = dict(
                uci_row=int(idx_te), obs_wc=float(row[0]), obs_Age_d=float(row[6]*28.0),
                obs_Pi_scm=float(row[1]), obs_Pi_ab=float(row[4]),
                peak_age_d=float(ts80[pk_i]*28.0), peak_fc=float(f80[pk_i]),
                trough_age_d=float(ts80[tr_i]*28.0), trough_fc=float(f80[tr_i]),
                drawdown_MPa=worst_dd,
                discrete_p1=pc.pcc1_bounded(fn_g7, row.reshape(1, -1))
            )
    sel_g7 = next(e for e in rec_g7["front"] if e["complexity"] == rec_g7["selected_complexity"])
    worst_info["seed7_grouped_C"] = rec_g7["selected_complexity"]
    worst_info["seed7_grouped_expr"] = sel_g7["expr"]
    json.dump(worst_info, open(os.path.join(d12b, "dcsr_grouped_s7_drawdown_diagnosis.json"), "w", encoding="utf-8"), indent=2)
    print("[RUN12b] grouped seed 7:", round(worst_info["drawdown_MPa"], 4), "MPa between",
          round(worst_info["peak_age_d"], 1), "and", round(worst_info["trough_age_d"], 1), "d", flush=True)

    wc_2k = np.linspace(df_u["wc"].min(), df_u["wc"].max(), 2000)
    t_2k = np.linspace(1.0 / 28.0, 365.0 / 28.0, 2000)
    v39_dir = pc.V39_RUNS
    dense_rows = []
    for proto, folder, prefix in [("Random", v39_dir, "main_DCSR"), ("Grouped", gp2_dir, "grouped_DCSR")]:
        for sd in pv.SEEDS:
            jfn = os.path.join(folder, f"{prefix}_{sd}.json")
            rec = json.load(open(jfn, encoding="utf-8"))
            c_lows = [e["complexity"] for e in rec["front"] if e["complexity"] <= 12]
            targets = [(c, f"C{c}") for c in c_lows]
            if rec["selected_complexity"] not in c_lows:
                targets.append((rec["selected_complexity"], f"sel_C{rec['selected_complexity']}"))
            for c_val, tag in targets:
                fn = pv.run_pred(rec, c_val)
                wc_v = 0; t_v = 0; mx_jw = 0.0; mx_jt = 0.0; out_r = 0; nf_c = 0
                for row in Xv_u:
                    Mw = np.tile(row, (2000, 1)); Mw[:, 0] = wc_2k
                    pw = fn(Mw)
                    if not np.all(np.isfinite(pw)): nf_c += 1
                    dw = np.diff(pw)
                    if np.any(dw > 1e-8): wc_v += 1; mx_jw = max(mx_jw, float(np.max(dw)))
                    Mt = np.tile(row, (2000, 1)); Mt[:, 6] = t_2k
                    pt = fn(Mt)
                    if not np.all(np.isfinite(pt)): nf_c += 1
                    dt = np.diff(pt)
                    if np.any(dt < -1e-8): t_v += 1; mx_jt = max(mx_jt, float(-np.min(dt)))
                    if np.any(pw < 0) or np.any(pw > 123.9) or np.any(pt < 0) or np.any(pt > 123.9):
                        out_r += 1
                dense_rows.append(dict(
                    protocol=proto, Seed=sd, member=tag, complexity=c_val,
                    is_selected=(c_val == rec["selected_complexity"]),
                    wc_viol_records=wc_v, t_viol_records=t_v,
                    dense_mono_pass=(wc_v == 0 and t_v == 0 and nf_c == 0),
                    max_jump_wc=mx_jw, max_drop_t=mx_jt, out_of_0_124_records=out_r, nonfin=nf_c
                ))
    df_d12b = pd.DataFrame(dense_rows)
    df_d12b.to_csv(os.path.join(d12b, "dcsr_dense_all_seeds.csv"), index=False)
    print("[RUN12b] compact members keeping both directions:",
          int(df_d12b[~df_d12b.is_selected]["dense_mono_pass"].sum()), "of", len(df_d12b[~df_d12b.is_selected]), flush=True)

    # ==========================================================================
    # RUN11b: Eq. (8) counts on the 2000-point grids with and without the singular bands
    # ==========================================================================
    d11b = makedir("RUN11b")
    _, t6_detail = published_eq8.audit()
    json.dump(t6_detail, open(os.path.join(d11b, "table6_singularity_detail.json"), "w", encoding="utf-8"), indent=2)
    print("[RUN11b] done", flush=True)

    # ==========================================================================
    # RUN16b: w/b and the three nearest 28 d records of each selected mix, and the pool
    # selection before and after screening on the five grouped seeds
    # ==========================================================================
    d16b = makedir("RUN16b")
    tr42, _, _, _, _ = pv.grouped_split(df_u, 42)
    R7_all = np.c_[C_u, W_u, df_u["BFS"].values, df_u["FA"].values,
                   df_u["SP"].values, df_u["CA"].values, df_u["FIA"].values]
    mu7, sd7 = R7_all[tr42].mean(0), np.maximum(R7_all[tr42].std(0), 1e-9)
    mask28 = df_u["Age"].values == 28
    R7_28 = R7_all[mask28]
    df28 = df_u[mask28].reset_index(drop=True)
    nn3 = NearestNeighbors(n_neighbors=3).fit((R7_28 - mu7) / sd7)

    for fn_name in ("mix_optimisation_demo.csv", "mix_optimisation_de_5restarts.csv"):
        src = sorted(glob.glob(os.path.join(R, "RUN16-*", fn_name)))[-1]
        df_o = pd.read_csv(src)
        wb_list, d_mean, d_list, wc_list = [], [], [], []
        for _, r in df_o.iterrows():
            if not bool(r["feasible"]):
                wb_list.append(np.nan); d_mean.append(np.nan); d_list.append(""); wc_list.append("")
                continue
            wb_list.append(float(r["W"] / (r["C"] + r["BFS"] + r["FA"])))
            x_vec = np.array([r["C"], r["W"], r["BFS"], r["FA"], r["SP"], r["CA"], r["FIA"]], float)
            dists, idxs = nn3.kneighbors(((x_vec - mu7) / sd7).reshape(1, -1))
            d_mean.append(float(np.mean(dists[0])))
            d_list.append(";".join(f"{v:.2f}" for v in dists[0]))
            wc_list.append(";".join(f"{df28.iloc[i]['wc']:.2f}" for i in idxs[0]))
        df_o["wb"] = wb_list
        df_o["nn3_zdist_mean"] = d_mean
        df_o["nn3_zdists"] = d_list
        df_o["nn3_wcs"] = wc_list
        df_o.to_csv(os.path.join(d16b, fn_name.replace(".csv", "_enriched.csv")), index=False)

    s5_rows = []
    for sd in pv.SEEDS:
        trg, _, _, _, _ = pv.grouped_split(df_u, sd)
        R7t = R7_all[trg]
        mu_s, sd_s = R7t.mean(0), np.maximum(R7t.std(0), 1e-9)
        bnds = [(float(R7t[:, i].min()), float(R7t[:, i].max())) for i in range(7)]
        ml, mh = float(R7t.sum(1).min()), float(R7t.sum(1).max())
        nn5_s = NearestNeighbors(n_neighbors=5).fit((R7t - mu_s) / sd_s)
        td_s, _ = nn5_s.kneighbors((R7t - mu_s) / sd_s)
        ad_s = float(np.quantile(td_s[:, 1:].mean(1), 0.95))
        nn3_s = NearestNeighbors(n_neighbors=3).fit((R7_28 - mu_s) / sd_s)
        rng_s = np.random.default_rng(sd)
        pl = np.column_stack([rng_s.uniform(lo, hi, 100000) for lo, hi in bnds])
        pm = pl.sum(1); pl = pl[(pm >= ml) & (pm <= mh)]
        in_ad_s = nn5_s.kneighbors((pl - mu_s) / sd_s)[0].mean(1) <= ad_s
        pl_ad = pl[in_ad_s]
        C_, W_, B_, F_, S_, CA_, FI_ = [pl_ad[:, i] for i in range(7)]
        pi_ad = np.c_[W_/np.maximum(C_, 1e-9), (B_+F_)/((B_+F_)+CA_+1e-9), B_/((B_+F_)+1e-9), S_/400.0,
                      (CA_+FI_)/1000.0 - (B_+F_)/400.0, FI_/(CA_+FI_+1e-9), np.ones(len(C_))]
        for mdl in ["SVR", "HGB", "GB", "MLP", "HGB-mono", "PGL"]:
            fn_m = pc.PGLClip0(clip0=True).fit(Xv_u[trg], y_u[trg]).predict if mdl == "PGL" else pv.fit_predict(mdl, Xv_u[trg], y_u[trg], sd)[1]
            pr = fn_m(pi_ad)
            v_wc = pc.bounded_dirs(fn_m, pi_ad, pv.PI_NAMES, [("wc", -1)], np.array([0.02*(Xv_u[:,0].max()-Xv_u[:,0].min())]*7), lbs={"wc":1e-9,"t":1/28.0})[0]["wc"]
            f_u = pr >= 40.0; f_s = (pr >= 40.0) & (~v_wc)
            i_u = np.where(f_u)[0][int(np.argmin(pl_ad[f_u, 0]))] if np.any(f_u) else -1
            i_s = np.where(f_s)[0][int(np.argmin(pl_ad[f_s, 0]))] if np.any(f_s) else -1
            nn_u = float(df28.iloc[nn3_s.kneighbors(((pl_ad[i_u]-mu_s)/sd_s).reshape(1,-1))[1][0]]["fc"].mean()) if i_u >= 0 else np.nan
            nn_s = float(df28.iloc[nn3_s.kneighbors(((pl_ad[i_s]-mu_s)/sd_s).reshape(1,-1))[1][0]]["fc"].mean()) if i_s >= 0 else np.nan
            s5_rows.append(dict(
                Seed=sd, Model=mdl,
                unscr_C=float(pl_ad[i_u, 0]) if i_u >= 0 else np.nan,
                unscr_viol=bool(v_wc[i_u]) if i_u >= 0 else False,
                unscr_nn3=nn_u,
                scr_C=float(pl_ad[i_s, 0]) if i_s >= 0 else np.nan,
                scr_nn3=nn_s,
                shifted=bool((i_u >= 0) and (i_s >= 0) and (i_u != i_s))
            ))
    df_s5 = pd.DataFrame(s5_rows)
    df_s5.to_csv(os.path.join(d16b, "opt16_5grouped_seeds.csv"), index=False)
    print("[RUN16b] selections changed by screening:", int(df_s5["shifted"].sum()), flush=True)
    print(f"done in {time.time()-t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
