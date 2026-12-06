"""PCC audit of Eq. (8) of Zhang et al. (2026), doi:10.1016/j.cscm.2026.e06435
(Table 6 and Table S22), with the means and SDs printed in their Table 4."""
import numpy as np

SOURCE_DOI = "10.1016/j.cscm.2026.e06435"
# Table 4, panel A gives the four input means and SDs. Panel C gives the output scale.
PRINTED_SCALER = {"wc": (0.748, 0.324), "FA": (52.01, 63.71), "SP": (6.13, 6.05),
                  "Age": (46.05, 61.65), "fc": (36.15, 16.80)}

def standardise(values, variable):
    mean, sd = PRINTED_SCALER[variable]
    return (np.asarray(values, dtype=float) - mean) / sd

def signed_sqrt(z):
    return np.sign(z) * np.sqrt(np.abs(z))

def strength(wc, fa, sp, age):
    u, f, s, t = (standardise(x, var) for x, var in
                  ((wc, "wc"), (fa, "FA"), (sp, "SP"), (age, "Age")))
    z = (0.1263 - 0.3775*u + 0.3513*signed_sqrt(u) - 0.6302*np.sin(u)
         + 1.2238*np.sin(t) - 0.6216*signed_sqrt(t) - 0.2181*f*s
         - 0.2919*s + 0.5833*signed_sqrt(s) + 0.5655*t)
    return PRINTED_SCALER["fc"][0] + PRINTED_SCALER["fc"][1]*z

def intervals(grid, mask):
    ids = np.flatnonzero(mask)
    if not len(ids):
        return []
    runs = np.split(ids, np.where(np.diff(ids) > 1)[0] + 1)
    return [[float(grid[i[0]]), float(grid[i[-1]]), len(i)] for i in runs]

def audit():
    age = np.linspace(1.0, 365.0, 2000)
    wc = np.linspace(0.267, 1.882, 2000)
    t, u = standardise(age, "Age"), standardise(wc, "wc")
    # Neither grid hits the singularity itself. Positive scale factors preserve each slope sign.
    age_bad = (1.2238*np.cos(t) - 0.3108/np.sqrt(np.abs(t)) + 0.5655) < 0
    wc_bad = (-0.3775 + 0.17565/np.sqrt(np.abs(u)) - 0.6302*np.cos(u)) > 0
    detail = {"n_grid": len(age)}
    for axis, x, z, bad in (("age", age, t, age_bad), ("wc", wc, u, wc_bad)):
        far = np.abs(z) >= 0.05
        key = "Age" if axis=="age" else "wc"
        detail[axis + "_singularity_center" + ("_d" if axis=="age" else "")] = PRINTED_SCALER[key][0]
        detail[axis + "_singularity_band" + ("_d" if axis=="age" else "")] = [float(x[~far].min()), float(x[~far].max())]
        detail[axis + "_n_excl_sing"] = int(far.sum())
        detail[axis + "_n_near_sing"] = int((~far).sum())
        detail[axis + "_viol_n_excl_sing"] = int(bad[far].sum())
        detail[axis + "_viol_n_all"] = int(bad.sum())
        detail[axis + "_viol_pct_excl_sing"] = float(bad[far].mean()*100)
        detail[axis + "_viol_pct_all"] = float(bad.mean()*100)
    wc_far = np.abs(u) >= 0.05
    detail["wc_pos_intervals_all"] = intervals(wc, wc_bad)
    detail["wc_pos_intervals_excl_sing"] = intervals(wc, wc_bad & wc_far)
    detail["wc_pos_pct_near_sing_only"] = float(wc_bad[~wc_far].mean()*100)
    y = strength(0.55, 0.0, 6.0, age)
    drops = np.maximum.accumulate(y) - y
    trough = int(np.argmax(drops))
    peak = int(np.argmax(y[:trough+1]))
    summary = {
        "age_viol_share_excl_sing": detail["age_viol_pct_excl_sing"]/100,
        "age_viol_share_all": float(age_bad.mean()),
        "wc_viol_share_excl_sing": detail["wc_viol_pct_excl_sing"]/100,
        "wc_viol_share_all": float(wc_bad.mean()),
        "wc_first_positive_gridpoint_all": detail["wc_pos_intervals_all"][0][0],
        "wc_first_positive_gridpoint_excl_sing": detail["wc_pos_intervals_excl_sing"][0][0],
        "drawdown_MPa": float(drops[trough]), "peak_age_d": float(age[peak]),
        "peak_fc": float(y[peak]), "trough_age_d": float(age[trough]), "trough_fc": float(y[trough]),
        **{"stats_"+k:list(v) for k,v in PRINTED_SCALER.items()}
    }
    return summary, detail

def verify_tables(summary, detail):
    # Compare with the values in Table 6 and check the slope signs by finite differences.
    np.testing.assert_array_equal(
        [detail["age_viol_n_excl_sing"], detail["age_n_excl_sing"], detail["age_n_near_sing"],
         detail["age_viol_n_all"], detail["wc_viol_n_excl_sing"], detail["wc_n_excl_sing"],
         detail["wc_n_near_sing"], detail["wc_viol_n_all"]], [852,1966,34,872,609,1960,40,633])
    np.testing.assert_allclose([summary["drawdown_MPa"]], [22.82], atol=0.005, rtol=0)
    np.testing.assert_allclose([summary["peak_age_d"], summary["trough_age_d"]], [160.1,315.1], atol=0.05, rtol=0)
    np.testing.assert_allclose([summary["peak_fc"], summary["trough_fc"]], [65.3,42.5], atol=0.05, rtol=0)
    age, wc = np.linspace(1.0,365.0,2000), np.linspace(0.267,1.882,2000)
    tests = [("age", age, "Age", strength(0.55,0,6,age+1e-5) < strength(0.55,0,6,age-1e-5)),
             ("wc", wc, "wc", strength(wc+1e-7,0,6,28) > strength(wc-1e-7,0,6,28))]
    for axis, grid, key, bad in tests:
        far = np.abs(standardise(grid,key)) >= .05
        assert int(bad.sum()) == detail[axis+"_viol_n_all"]
        assert int(bad[far].sum()) == detail[axis+"_viol_n_excl_sing"]
    assert intervals(wc, tests[1][-1]) == detail["wc_pos_intervals_all"]

