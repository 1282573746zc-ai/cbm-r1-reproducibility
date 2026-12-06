"""Build the modelling tables from the source worksheets and check them against
data/uci_model.xlsx and data/guangxi_model.xlsx. Row order is kept."""
import numpy as np
import pandas as pd
import study_paths as paths

def prepare():
    u = pd.read_excel(paths.UCI_RAW)
    data = u.drop(columns=[u.columns[0], u.columns[3]]).copy()
    data.insert(0, " w/c", np.round(u.iloc[:, 3] / u.iloc[:, 0], 3))
    raw = pd.read_excel(paths.GX_RAW, sheet_name="抗压强度")
    gx = raw[["Cement","Water","Fly_Ash","Water_reducing_Admixture","Coarse_Aggregates",
              "Fine_Aggregates","Time","Strength"]].copy()
    gx.columns = ["Cement","Water","Fly_Ash","Superplasticizer","Coarse_Aggregate","Fine_Aggregate","Age","Strength"]
    gx.insert(2, "BFS", 0)
    for name, result, frozen in [("uci",data,paths.UCI),("guangxi",gx,paths.GX)]:
        pd.testing.assert_frame_equal(result,pd.read_excel(frozen),check_dtype=False,check_exact=False,rtol=0,atol=1e-12)
        out = paths.BUILD / "prepared"
        out.mkdir(parents=True,exist_ok=True)
        result.to_csv(out/(name+".csv"),index=False)
    excluded=(raw.Accelerating_Agent.fillna(0)>0)|(raw.Silica_Fume.fillna(0)>0)
    assert excluded.sum()==56 and (~excluded).sum()==1614
    return {"uci_rows":len(data),"guangxi_rows":len(gx),"guangxi_sensitivity_exclusions":int(excluded.sum())}
if __name__=="__main__":
    print(prepare())

