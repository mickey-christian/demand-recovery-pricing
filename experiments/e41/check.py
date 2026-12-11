"""E4.1 base, input, numerical, convergence and final-run regression checks."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .common import MODULE,ROOT,SCENARIOS,GROUPS,METHODS,check_base,load_checkpoint,runtime_versions,write_json
from .data import E41Data
from .summarize import validate_metrics


def compare_reference(frame,tolerance=1e-8):
    reference=pd.read_csv(MODULE/"reference/metrics_per_round.csv",float_precision="round_trip")
    joined=frame.merge(reference,on=["scenario_id","round_id","group","method"],suffixes=("_actual","_reference"),validate="one_to_one")
    if len(joined)!=len(frame):
        raise ValueError("Some rows have no final-run reference")
    columns=["profit","profit_ratio","regret","price_mae","price_bias","price_mean","demand_mae","demand_bias",
             "demand_mae_available","fit_seed","n_censored","n_recovery_common","n_identified","recovery_coverage","r_actual","zero_inventory_rate"]
    differences={}
    for col in columns:
        a,b=joined[col+"_actual"].to_numpy(float),joined[col+"_reference"].to_numpy(float)
        np.testing.assert_allclose(a,b,rtol=0,atol=tolerance,equal_nan=True,err_msg=col)
        mask=np.isfinite(a)&np.isfinite(b)
        differences[col]=float(np.max(np.abs(a[mask]-b[mask]))) if mask.any() else None
    return {"rows_compared":len(joined),"absolute_tolerance":tolerance,"maximum_absolute_differences":differences,
            "excluded":"Elapsed times and newly available baseline Q diagnostics are not numerical regression targets."}


def check_results(output,data=None):
    frame=pd.read_csv(output/"metrics_per_round.csv",float_precision="round_trip")
    rounds=validate_metrics(frame)
    for _,part in frame.groupby(["scenario_id","round_id","group"]):
        oracle=part[part.method.eq("oracle")].profit.iloc[0]
        np.testing.assert_allclose(part.profit_ratio,part.profit/oracle,rtol=0,atol=1e-13)
        np.testing.assert_allclose(part.regret,oracle-part.profit,rtol=0,atol=1e-13)
        if part.n_recovery_common.nunique()!=1:
            raise ValueError("Primary recovery populations are not shared")
    for _,part in frame.groupby(["scenario_id","round_id","method"]):
        by=part.set_index("group")
        for metric in ("profit","regret","price_mae","price_bias","price_mean"):
            np.testing.assert_allclose(by.loc["Overall",metric],(by.loc["Low",metric]+by.loc["High",metric])/2,rtol=0,atol=1e-12)
        if by.method.iloc[0]!="oracle":
            for metric in ("demand_mae","demand_bias"):
                expected=(by.loc["Low",metric]*by.loc["Low","n_recovery_common"]+
                          by.loc["High",metric]*by.loc["High","n_recovery_common"])/by.loc["Overall","n_recovery_common"]
                np.testing.assert_allclose(by.loc["Overall",metric],expected,rtol=0,atol=1e-12)
    checkpoints=0
    if (output/"run_manifest.json").exists():
        manifest=json.loads((output/"run_manifest.json").read_text())
        oracle={}
        for rep in range(1,rounds+1):
            test=data.test(rep) if data is not None else None
            for sid in SCENARIOS:
                prices,errors,rows,diag,meta=load_checkpoint(output/"rounds"/sid/f"{rep:03}.npz",manifest["run_signature"])
                if rep in oracle:
                    np.testing.assert_array_equal(prices[0],oracle[rep])
                else:
                    oracle[rep]=prices[0]
                common=np.isfinite(errors).all(axis=0)
                if data is not None:
                    from pricing_sim.evaluation import evaluate_any
                    from pricing_sim.scenarios import group_of
                    from pricing_sim.data_store import load_config
                    pred=evaluate_any(test,{m:prices[i] for i,m in enumerate(METHODS)},load_config(ROOT/"config/paper.yaml"))
                    train=data.train(sid,rep)
                    tg,rg=group_of(test.x1,test.x2),group_of(train.x1,train.x2)
                    for row in rows:
                        g,m=row["group"],row["method"]
                        test_mask=np.ones(2000,bool) if g=="Overall" else tg==g
                        train_mask=common&(np.ones(2000,bool) if g=="Overall" else rg==g)
                        np.testing.assert_allclose(pred.loc[test_mask,"profit_"+m].mean(),row["profit"],rtol=0,atol=1e-12)
                        if m!="oracle":
                            error=errors[METHODS[1:].index(m)]
                            np.testing.assert_allclose([np.abs(error[train_mask]).mean(),error[train_mask].mean()],
                                                      [row["demand_mae"],row["demand_bias"]],rtol=0,atol=1e-12)
                checkpoints+=1
        fits=pd.read_csv(output/"cp_fit_diagnostics.csv")
        if len(fits)!=5*rounds*4 or not fits.success.all():
            raise ValueError("Missing or unsuccessful full/held-out CP fits")
        if (fits.minimum_domain_rate < -1e-6).any():
            raise ValueError("Invalid CP domain mean")
    summary=pd.read_csv(output/"metrics_summary.csv")
    if not summary.n_repeats.eq(rounds).all():
        raise ValueError("Effective summary round counts differ")
    if rounds>1 and not np.isfinite(summary[["value","standard_error","ci95_low","ci95_high"]].to_numpy()).all():
        raise ValueError("Invalid summary uncertainty")
    from pricing_sim import learning,survival
    if learning.PricingPipeline.fit.__globals__["SurvivalForest"] is not survival.SurvivalForest:
        raise RuntimeError("Shared forest constructor was patched")
    return {"status":"passed","experiment":"E4.1","scenario_count":5,"rounds_per_scenario":rounds,
            "metric_rows":len(frame),"checkpoints_validated":checkpoints,"cp_fits":checkpoints*4,
            "public_evaluator_rechecked":data is not None,"public_forest_constructor_unchanged":True,
            "scope":"Five Poisson scenarios only"}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path)
    parser.add_argument("--data",type=Path)
    parser.add_argument("--data-source",choices=("auto","csv","generator"),default="auto")
    parser.add_argument("--rounds",type=int,default=1)
    parser.add_argument("--compare-reference",action="store_true")
    parser.add_argument("--json",type=Path)
    args=parser.parse_args(argv)
    base=check_base()
    report={"base_zip_sha256":base["zip_sha256"],"shared_files_match":True,"runtime":runtime_versions()}
    if args.results:
        data=E41Data(args.data,args.data_source) if args.data is not None or args.data_source!="auto" else None
        report["results"]=check_results(args.results,data)
        if args.compare_reference:
            report["reference_comparison"]=compare_reference(pd.read_csv(args.results/"metrics_per_round.csv",float_precision="round_trip"))
    else:
        if args.compare_reference or not 1<=args.rounds<=100:
            parser.error("Reference comparison needs --results; input rounds must be 1..100")
        data=E41Data(args.data,args.data_source)
        for rep in range(1,args.rounds+1):
            data.test(rep)
            for sid in SCENARIOS:
                data.train(sid,rep)
        report["input_checks"]={"scenario_count":5,"rounds":args.rounds,"train_rows":2000,"test_rows":2000,
                                "training_fields":7,"groups_each":1000,"data":data.identity}
    if args.json:
        write_json(args.json,report)
    print(json.dumps(report,indent=2,ensure_ascii=False))


if __name__=="__main__":
    main()
