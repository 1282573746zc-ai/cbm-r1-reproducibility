# -*- coding: utf-8 -*-
"""Table 1, measured strength between test ages (Sections 3.3.1 and 5.4), the PGL
variants of Table 9 that are not in RUN07, the ten-fold cross-validation of Table S8
and the counts of functional forms in Section 4.5 (RUN19)."""
import glob
import json
import os

import pandas as pd
from sklearn.model_selection import KFold

import physics_v40_all as pv
import physics_v41_core as pc

STAMP = "20261205"  # date label of this run
WC, TAU, SAND = 0, 6, 5


def nodes(nd):
    yield nd
    if nd[0] == "u":
        yield from nodes(nd[2])
    elif nd[0] == "b":
        yield from nodes(nd[2])
        yield from nodes(nd[3])


def variables(nd):
    return {n[1] for n in nodes(nd) if n[0] == "v"}


def inverse_of(n):
    # argument of 1/x, written either as inv(x) or as 1/x
    if n[0] == "u" and n[1] == "inv":
        return n[2]
    if n[0] == "b" and n[1] == "div" and n[2] == ("c", 1.0):
        return n[3]
    return None


def forms(tree):
    wc_div = any((n[0] == "u" and n[1] == "inv" and n[2] == ("v", WC)) or
                 (n[0] == "b" and n[1] == "div" and n[3] == ("v", WC)) for n in nodes(tree))
    wc_plain = any(inverse_of(n) == ("v", WC) for n in nodes(tree))
    ln_tau = any(n[0] == "u" and n[1] == "log" and n[2] == ("v", TAU) for n in nodes(tree))
    # hyperbolic age block 1/(a + tau), a free of tau; returns the variables in a
    hyper = []
    for n in nodes(tree):
        d = inverse_of(n)
        if d is not None and d[0] == "b" and d[1] == "add":
            for x, a in ((d[2], d[3]), (d[3], d[2])):
                if x == ("v", TAU) and TAU not in variables(a):
                    hyper.append(variables(a))
    # block 1/(1/tau + c) of the random seed-42 front
    recip = any(d is not None and d[0] == "b" and d[1] in ("add", "sub") and
                (inverse_of(d[2]) == ("v", TAU) or inverse_of(d[3]) == ("v", TAU))
                for d in (inverse_of(n) for n in nodes(tree)))
    return wc_div, wc_plain, ln_tau, hyper, recip


def main():
    df_u = pv.load_data(pc.DATA_UCI)
    X_u, y_u = pv.build_pi(df_u)
    Xv_u = X_u.values
    df_e = pv.load_data(pc.DATA_EXT)
    d = os.path.join(pc.RUN_ROOT, f"RUN19-v41-{STAMP}")
    os.makedirs(d, exist_ok=True)
    json.dump({"seeds": pv.SEEDS, "kfold": {"n_splits": 10, "shuffle": True, "random_state": 42}},
              open(os.path.join(d, "config.json"), "w", encoding="utf-8"), indent=2)

    # Table 1
    t1 = df_u[["wc", "BFS", "FA", "SP", "CA", "FIA", "Age", "fc"]]
    pd.DataFrame({"Mean": t1.mean(), "SD": t1.std(), "Min": t1.min(), "Q1": t1.quantile(.25),
                  "Median": t1.median(), "Q3": t1.quantile(.75), "Max": t1.max(),
                  "Skewness": t1.skew()}).to_csv(os.path.join(d, "table1_descriptive.csv"))

    # measured strength between adjacent test ages of one mix (repeated tests averaged)
    m = (df_u.assign(mix=pv.mix_keys(df_u)).groupby(["mix", "Age"], as_index=False)["fc"].mean()
         .sort_values(["mix", "Age"]))
    step = m.groupby("mix")["fc"].diff().dropna()
    g = df_e.assign(mix=pv.mix_keys(df_e)).groupby(["mix", "Age"], as_index=False)["fc"].mean()
    g = g.pivot(index="mix", columns="Age", values="fc").dropna()
    ages = dict(uci_mixes=int(m.mix.nunique()),
                uci_mixes_two_or_more_ages=int((m.groupby("mix").size() >= 2).sum()),
                uci_adjacent_comparisons=int(len(step)), uci_rise=int((step > 0).sum()),
                uci_fall=int((step < 0).sum()), uci_records_above_90d=int((df_u.Age > 90).sum()),
                guangxi_mixes_7_and_28d=int(len(g)), guangxi_28d_above_7d=int((g[28.0] > g[7.0]).sum()))
    json.dump(ages, open(os.path.join(d, "age_comparisons.json"), "w", encoding="utf-8"), indent=2)
    print("[RUN19]", ages, flush=True)

    # Table 9: PGL without sign bounds and PGL-lntau, both with the output floor
    rows = []
    for proto in ("Grouped", "Random"):
        for sd in pv.SEEDS:
            tr, va, te = pv.grouped_split(df_u, sd)[:3] if proto == "Grouped" else pv.split(len(y_u), sd)
            for name, model in (("PGL_no_sign_bounds", pc.PGLClip0(signs=False)), ("PGL_lntau", pc.PGLClip0(age="log"))):
                fn = model.fit(Xv_u[tr], y_u[tr]).predict
                rows.append(dict(protocol=proto, variant=name, seed=sd, R2_test=pv.r2(fn(Xv_u[te]), y_u[te]),
                                 MVR_union=pc.pcc1_bounded(fn, Xv_u[te])["MVR_union"]))
    pd.DataFrame(rows).to_csv(os.path.join(d, "pgl_variants.csv"), index=False)

    # Table S8: ten-fold cross-validation by record
    rows = []
    for k, (tr, te) in enumerate(KFold(10, shuffle=True, random_state=42).split(Xv_u)):
        for mdl in ("PGL", "GB", "RF", "SVR", "MLP-light"):
            fn = pc.PGLClip0().fit(Xv_u[tr], y_u[tr]).predict if mdl == "PGL" else pv.fit_predict(mdl, Xv_u[tr], y_u[tr], 42)[1]
            pe = fn(Xv_u[te])
            rows.append(dict(Model=mdl, fold=k, R2=pv.r2(pe, y_u[te]), RMSE=pv.rmse(pe, y_u[te])))
    pd.DataFrame(rows).to_csv(os.path.join(d, "tenfold_cv.csv"), index=False)

    # Section 4.5: functional forms on the five grouped fronts and the random seed-42 front
    gp_dir = sorted(glob.glob(os.path.join(pc.RUN_ROOT, "RUN02-*/gp_grouped_runs")))[-1]
    rows = []
    for model in ("DCSR", "SR-uncon"):
        for sd in pv.SEEDS:
            rec = json.load(open(os.path.join(gp_dir, f"grouped_{model}_{sd}.json"), encoding="utf-8"))
            for e in rec["front"]:
                wc_div, wc_plain, ln_tau, hyper, _ = forms(pv.tree_from_json(e["tree"]))
                rows.append(dict(front="grouped", model=model, seed=sd, complexity=e["complexity"],
                                 wc_reciprocal_or_divisor=wc_div, wc_plain_reciprocal=wc_plain, ln_tau=ln_tau,
                                 hyperbolic_block=bool(hyper),
                                 hyperbolic_a_constant=bool(hyper) and all(len(v) == 0 for v in hyper),
                                 hyperbolic_a_with_sand=any(SAND in v for v in hyper)))
    rec = json.load(open(os.path.join(pc.V39_RUNS, "main_DCSR_42.json"), encoding="utf-8"))
    for e in rec["front"]:
        tree = pv.tree_from_json(e["tree"])
        rows.append(dict(front="random", model="DCSR", seed=42, complexity=e["complexity"],
                         has_age=TAU in variables(tree), reciprocal_age_block=forms(tree)[4]))
    f = pd.DataFrame(rows)
    f.to_csv(os.path.join(d, "dcsr_front_forms.csv"), index=False)
    gr = f[f.front == "grouped"].groupby("model")[["wc_reciprocal_or_divisor", "wc_plain_reciprocal", "ln_tau",
                                                   "hyperbolic_block", "hyperbolic_a_constant",
                                                   "hyperbolic_a_with_sand"]].sum()
    print("[RUN19] grouped fronts:\n" + gr.to_string(), flush=True)


if __name__ == "__main__":
    main()
