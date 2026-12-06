"""Quick check of the package against the archived results (about 10 s).

Rebuilds the modelling tables, the Eq. (8) audit and all 240 index lists, refits PGL
and GB on the main splits, re-evaluates the archived GP fronts and recomputes the
corrected comparisons. Stops with an AssertionError at the first mismatch.
"""
import json

import numpy as np
import pandas as pd

import physics_v40_all as pv
import physics_v41_core as pc
import study_paths as paths
from prepare import prepare
from stats import check as check_stats

def archived(pattern):
    return pd.read_csv(next(paths.REF.glob(pattern)))

def main():
    from published_eq8 import audit, verify_tables
    report=prepare()
    summary, detail = audit()
    verify_tables(summary, detail)
    for expected, pattern in [(summary,"RUN11-*/table6_recomputed.json"),
                              (detail,"RUN11b-*/table6_singularity_detail.json")]:
        stored = json.loads(next(paths.REF.glob(pattern)).read_text(encoding="utf-8"))
        assert stored.keys() == expected.keys()
        for field, value in expected.items():
            np.testing.assert_allclose(stored[field], value, rtol=1e-12, atol=1e-12, err_msg=field)
    report["published_eq8"] = {"age_violations_outside_band":detail["age_viol_n_excl_sing"],
                               "wc_violations_outside_band":detail["wc_viol_n_excl_sing"],
                               "drawdown_MPa":summary["drawdown_MPa"]}

    pc.run_unit_tests()
    data={"UCI":pv.load_data(paths.UCI),"EXT":pv.load_data(paths.GX)}
    partitions=archived("RUN18-*/splits/all_split_indices.csv")
    groups=partitions.groupby(["dataset","protocol","seed"])
    assert len(groups)==80 and len(partitions)==240
    for (name,protocol,seed),rows in groups:
        df=data[name]
        if protocol.startswith("Grouped"):
            tr,va,te,nmix,ndup=pv.grouped_split(df,seed)
            assert (nmix,ndup)==({"UCI":(427,25),"EXT":(719,52)}[name])
            keys=pv.mix_keys(df)
            assert not(set(keys[tr])&set(keys[va]) or set(keys[tr])&set(keys[te]) or set(keys[va])&set(keys[te]))
            assert set(np.r_[tr,va,te])==set(np.flatnonzero(~df.duplicated()))
        else:
            tr,va,te=pv.split(len(df),seed)
            assert len(set(np.r_[tr,va,te]))==len(df)
        for part,ids in zip(("train","val","test"),(tr,va,te)):
            row=rows[rows.split==part].iloc[0]
            assert len(ids)==row.n
            np.testing.assert_array_equal(ids,json.loads(row.indices))
    report.update(partitions=80,ordered_index_lists=240)
    g=archived("RUN02-*/grouped_all_models.csv")
    r=archived("RUN09-*/pcc1_bounded_random5.csv")
    ext=archived("RUN14-*/external_bounded.csv")
    summary=[]
    for name,df in data.items():
        X,y=pv.build_pi(df); X=X.values
        for protocol in ("Grouped","Random"):
            ref=(g if protocol=="Grouped" else r) if name=="UCI" else ext[ext.protocol==protocol]
            for sd in pv.SEEDS:
                tr,va,te=pv.grouped_split(df,sd)[:3] if protocol=="Grouped" else pv.split(len(y),sd)
                predictions={"PGL":pc.PGLClip0().fit(X[tr],y[tr]).predict}
                nodes=None
                if name=="UCI":
                    gb=pv.make_model("GB",sd).fit(X[tr],y[tr])
                    nodes=sum(tree.tree_.node_count for tree in gb.estimators_.ravel())
                    predictions["GB"]=gb.predict
                    for mdl in ("DCSR","SR-uncon"):
                        path=(next(paths.REF.glob("RUN02-*/gp_grouped_runs"))/f"grouped_{mdl}_{sd}.json"
                              if protocol=="Grouped" else paths.FRONT/f"main_{mdl}_{sd}.json")
                        rec=json.loads(path.read_text(encoding="utf-8"))
                        for member in rec["front"]:
                            fn=pv.run_pred(rec,member["complexity"])
                            np.testing.assert_allclose(pv.r2(fn(X[te]),y[te]),member["test_r2"],rtol=0,atol=1e-10)
                        predictions[mdl]=pv.run_pred(rec)
                for mdl,fn in predictions.items():
                    pred=fn(X[te]); row=ref[(ref.Seed==sd)&(ref.Model==mdl)].iloc[0]
                    values={"R2_test":pv.r2(pred,y[te]),"RMSE_test":pv.rmse(pred,y[te]),
                            "MVR_union":pc.pcc1_bounded(fn,X[te])["MVR_union"]}
                    for key,val in values.items():
                        np.testing.assert_allclose(val,row[key],atol=3e-6,rtol=1e-6,err_msg=f"{name} {protocol} {sd} {mdl} {key}")
                    summary.append(dict(dataset=name,protocol=protocol,seed=sd,model=mdl,
                                        gb_nodes=nodes if mdl=="GB" else None,**values))
    result=pd.DataFrame(summary)
    report["model_split_checks"]=len(result)
    sizes=archived("RUN15-*/pgl_vs_hgbmono_4d.csv")
    for protocol in ("Grouped","Random"):
        got=result[(result.dataset=="UCI")&(result.model=="GB")&(result.protocol==protocol)].set_index("seed").gb_nodes
        ref=sizes[(sizes.Model=="GB")&(sizes.protocol==protocol)].set_index("Seed").n_params_or_nodes
        assert (got.loc[pv.SEEDS].astype(int).values==ref.loc[pv.SEEDS].values).all(), (protocol,got,ref)
        report["gb_mean_nodes_"+protocol]=float(got.mean())
    report.update(check_stats())
    result.to_csv(paths.BUILD/"checked_model_results.csv",index=False)
    (paths.BUILD/"verification.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))
if __name__=="__main__":
    main()

