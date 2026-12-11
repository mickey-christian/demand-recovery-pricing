"""Validate E3 integration, numerical output, and optional archived references."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import (MODULE, SCENARIOS, GROUPS, METHODS, check_base, load_checkpoint,
                     runtime_versions, write_json)
from .data import E3Data
from .summarize import validate_metrics


def compare_reference(frame, tolerance=1e-8):
    reference=pd.read_csv(MODULE/"reference/metrics_per_round.csv",float_precision="round_trip")
    keys=["scenario_id","round_id","group","method"]
    joined=frame.merge(reference,on=keys,suffixes=("_actual","_reference"),validate="one_to_one")
    if len(joined)!=len(frame):
        raise ValueError("Some actual rows are absent from the reference")
    columns=["profit","profit_ratio","regret","price_mae","price_bias","price_mean","demand_mae",
             "fit_seed","n_censored","n_identified","r_actual","zero_inventory_rate"]
    differences={}
    for name in columns:
        a=joined[name+"_actual"].to_numpy(float)
        b=joined[name+"_reference"].to_numpy(float)
        np.testing.assert_allclose(a,b,rtol=0,atol=tolerance,equal_nan=True,err_msg=name)
        finite=np.isfinite(a)&np.isfinite(b)
        differences[name]=float(np.max(np.abs(a[finite]-b[finite]))) if finite.any() else None
    return {"rows_compared":len(joined),"atol":tolerance,"maximum_absolute_differences":differences}


def check_results(output: Path, data=None):
    frame=pd.read_csv(output/"metrics_per_round.csv",float_precision="round_trip")
    rounds=validate_metrics(frame)
    if len(frame)!=81*rounds:
        raise ValueError("Incorrect E3 result row count")
    summary=pd.read_csv(output/"metrics_summary.csv",float_precision="round_trip")
    if not summary.n_rounds.eq(rounds).all():
        raise ValueError("Summary effective rounds differ")
    if rounds>1:
        if not np.isfinite(summary[["mean","se","ci95_low","ci95_high"]].to_numpy()).all():
            raise ValueError("Nonfinite summary CI")
        if not ((summary.ci95_low<=summary["mean"])&(summary["mean"]<=summary.ci95_high)).all():
            raise ValueError("Summary estimate outside its own interval")
    for (sid,rep,method),part in frame.groupby(["scenario_id","round_id","method"]):
        by=part.set_index("group")
        for metric in ("profit","regret","price_mae","price_bias","price_mean"):
            np.testing.assert_allclose(by.loc["Overall",metric],(by.loc["Low",metric]+by.loc["High",metric])/2,rtol=0,atol=1e-12)
        if method!="oracle":
            if not (by.n_identified<=by.n_censored).all() or not (by.n_identified>0).all():
                raise ValueError("Invalid recovery observation counts")
            expected=(by.loc["Low","demand_mae"]*by.loc["Low","n_identified"]+
                      by.loc["High","demand_mae"]*by.loc["High","n_identified"])/by.loc["Overall","n_identified"]
            np.testing.assert_allclose(by.loc["Overall","demand_mae"],expected,rtol=0,atol=1e-12)
    gains=pd.read_csv(output/"profit_contributions.csv").set_index("group")
    np.testing.assert_allclose(gains.loc["Low","mean"]+gains.loc["High","mean"],gains.loc["Overall","mean"],rtol=0,atol=1e-12)
    manifest_path=output/"run_manifest.json"
    checkpoints=0
    if manifest_path.exists():
        manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
        oracle={}
        for rep in range(1,rounds+1):
            test=data.test(rep) if data is not None else None
            for sid in SCENARIOS:
                prices,errors,metadata,rows=load_checkpoint(output/"rounds"/sid/f"{rep:03}.npz",manifest["run_signature"])
                if rep in oracle:
                    np.testing.assert_array_equal(oracle[rep],prices[:,0])
                else:
                    oracle[rep]=prices[:,0]
                if data is not None:
                    from pricing_sim.evaluation import evaluate_any
                    from pricing_sim.data_store import load_config
                    from pricing_sim.scenarios import group_of
                    from .common import ROOT
                    config=load_config(ROOT/"config/paper.yaml")
                    pred=evaluate_any(test,{m:prices[:,i] for i,m in enumerate(METHODS)},config)
                    test_groups=group_of(test.x1,test.x2)
                    train=data.train(sid,rep)
                    training_groups=group_of(train.x1,train.x2)
                    for row in rows:
                        g,m=row["group"],row["method"]
                        mask=np.ones(2000,bool) if g=="Overall" else test_groups==g
                        np.testing.assert_allclose(pred.loc[mask,"profit_"+m].mean(),row["profit"],rtol=0,atol=1e-12)
                        if m!="oracle":
                            error=errors[METHODS[1:].index(m)]
                            valid=np.isfinite(error)&(np.ones(2000,bool) if g=="Overall" else training_groups==g)
                            np.testing.assert_allclose(error[valid].mean(),row["demand_mae"],rtol=0,atol=1e-12)
                checkpoints+=1
    return {"experiment":"E3","scenario_count":9,"rounds_per_scenario":rounds,
            "metrics_rows":len(frame),"groups":list(GROUPS),"methods":list(METHODS),
            "checkpoints_validated":checkpoints,"public_evaluator_rechecked":data is not None,
            "group_weighting":"pricing 50/50; recovery weighted by identifiable censored observations",
            "status":"passed"}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path)
    parser.add_argument("--data",type=Path)
    parser.add_argument("--data-source",choices=("auto","csv","generator"),default="auto")
    parser.add_argument("--rounds",type=int,default=1,help="Preflight checks input rounds 1..N, without training")
    parser.add_argument("--compare-reference",action="store_true")
    parser.add_argument("--json",type=Path,help="Optional report path")
    args=parser.parse_args(argv)
    base=check_base()
    report={"base_zip_sha256":base["zip_sha256"],"shared_files_match":True,"runtime":runtime_versions()}
    if args.results:
        data=E3Data(args.data,args.data_source) if args.data is not None or args.data_source!="auto" else None
        report["results"]=check_results(args.results,data)
        if args.compare_reference:
            frame=pd.read_csv(args.results/"metrics_per_round.csv",float_precision="round_trip")
            report["reference_comparison"]=compare_reference(frame)
    else:
        if args.compare_reference:
            parser.error("--compare-reference requires --results")
        if not 1<=args.rounds<=100:
            parser.error("rounds must be 1..100")
        data=E3Data(args.data,args.data_source)
        for rep in range(1,args.rounds+1):
            data.test(rep)
            for sid in SCENARIOS:
                data.train(sid,rep)
        report["input_checks"]={"data":data.identity,"scenario_count":9,"rounds":args.rounds,
                               "training_fields":7,"train_rows":2000,"test_rows":2000,"groups_each":1000}
    if args.json:
        write_json(args.json,report)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
