"""Corrected comparisons over the 30 repeated splits, recomputed from the archived
per-split results and checked against RUN03b."""
import json
import numpy as np
import pandas as pd
import study_paths as paths
from run_phase1_gp import nadeau_bengio_ci
from run_phase1c_supplements import holm_bonferroni

def check():
    seeds=pd.read_csv(next(paths.REF.glob("RUN03-*/thirty_splits_bounded.csv")))
    ref=pd.read_csv(next(paths.REF.glob("RUN03b-*/nadeau_bengio_holm.csv")))
    rows=[]
    for r in ref.itertuples():
        d=seeds[seeds.protocol==r.protocol]
        a,b=r.comparison.split(" vs ")
        pivot=d.pivot(index="Seed",columns="Model",values=r.metric)
        assert list(pivot.index)==list(range(100,130))
        diff=pivot[a]-pivot[b]
        mean,lo,hi,t,p=nadeau_bengio_ci(diff,d.n_train.mean(),d.n_test.mean())
        rows.append([r.protocol,r.metric,r.comparison,mean,lo,hi,t,p])
    out=pd.DataFrame(rows,columns=["protocol","metric","comparison","mean_diff","nb_ci95_lo","nb_ci95_hi","nb_t","nb_p"])
    for _,part in out.groupby("protocol"):
        for col,ids in [("nb_p_holm_all10pairs",part.index),("nb_p_holm_family14",part.index[part.comparison.str.startswith("PGL vs ")])]:
            out.loc[ids,col]=holm_bonferroni(out.loc[ids,"nb_p"])
    for col in out.columns[3:]:
        np.testing.assert_allclose(out[col],ref[col],atol=2e-11,rtol=1e-8,equal_nan=True,err_msg=col)
    paths.BUILD.mkdir(parents=True,exist_ok=True)
    out.to_csv(paths.BUILD/"paired_statistics.csv",index=False)
    return {"paired_comparisons":len(out),"resamples_per_comparison":30}
if __name__=="__main__":
    print(json.dumps(check(),indent=2))

