"""The last-run E4.1 summary statistics; no cross-market experiment code."""
from __future__ import annotations
import argparse
import csv
import gzip
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from pricing_sim.evaluation import summarize
from .common import SCENARIOS, METHODS, GROUPS, MODULE, load_checkpoint, write_json, digest

def mean_ci(values):
    values = np.asarray(values, dtype=float)
    assert len(values) >= 1 and np.isfinite(values).all()
    if len(values) == 1:
        return float(values[0]), np.nan, np.nan, np.nan
    value = float(values.mean())
    se = float(values.std(ddof=1) / np.sqrt(len(values)))
    return value, se, value-1.96*se, value+1.96*se

def summaries(frame):
    rows = []
    mapping = {"average_expected_profit":"profit","performance_ratio":"profit_ratio"}
    for (sid,group), part in frame.groupby(["scenario_id","group"]):
        shared = summarize(part.rename(columns={"round_id":"run","profit":"average_expected_profit",
                                               "profit_ratio":"performance_ratio"}))
        shared["metric"] = shared.metric.replace(mapping)
        for entry in shared.to_dict("records"):
            rows.append({"scenario_id":sid,"market":"poisson","group":group,
                         "n_repeats":len(part[part.method.eq(entry["method"])]),**entry})
        for method, values in part.groupby("method"):
            for metric in ("demand_mae","demand_bias","demand_mae_available","recovery_coverage",
                           "q_mae","price_mean","fit_seconds","oof_recovery_fit_seconds"):
                sample = values[metric].dropna().to_numpy()
                if len(sample) == 0:
                    continue
                value,se,lo,hi = mean_ci(sample)
                rows.append({"scenario_id":sid,"market":"poisson","group":group,
                             "method":method,"metric":metric,"n_repeats":len(sample),
                             "value":value,"standard_error":se,"ci95_low":lo,"ci95_high":hi})
    return pd.DataFrame(rows)

def paired_differences(frame):
    rows = []
    for (sid,group), part in frame.groupby(["scenario_id","group"]):
        for first, second in (("censored_poisson","censoring_aware"),
                              ("censored_poisson","naive"),("censoring_aware","naive")):
            a = part[part.method.eq(first)].sort_values("round_id")
            b = part[part.method.eq(second)].sort_values("round_id")
            oracle = part[part.method.eq("oracle")].sort_values("round_id").profit.to_numpy()
            assert a.round_id.tolist() == b.round_id.tolist()
            for metric in ("profit","profit_ratio_pp","regret","price_mae","price_bias","demand_mae"):
                if metric == "profit_ratio_pp":
                    raw = a.profit.to_numpy()-b.profit.to_numpy()
                    estimate = float(raw.mean()/oracle.mean())
                    influence = (raw-estimate*oracle)/oracle.mean()*100
                    se = float(influence.std(ddof=1)/np.sqrt(len(raw)))
                    value = estimate*100
                    lo,hi = value-1.96*se,value+1.96*se
                    test = stats.ttest_1samp(raw,0)
                else:
                    raw = a[metric].to_numpy()-b[metric].to_numpy()
                    value,se,lo,hi = mean_ci(raw)
                    test = stats.ttest_1samp(raw,0)
                rows.append({"scenario_id":sid,"market":"poisson","group":group,
                             "comparison":f"{first}_minus_{second}","metric":metric,
                             "n_pairs":len(raw),"estimate":value,"standard_error":se,
                             "ci95_low":lo,"ci95_high":hi,
                             "paired_t":float(test.statistic),"paired_t_p":float(test.pvalue)})
    return pd.DataFrame(rows)


def validate_metrics(frame):
    if set(frame.scenario_id)!=set(SCENARIOS) or set(frame.market)!={"poisson"}:
        raise ValueError("Only the five E4.1 Poisson scenarios are allowed")
    keys=["scenario_id","round_id","group","method"]
    if frame.duplicated(keys).any():
        raise ValueError("Duplicate E4.1 metric rows")
    rounds=sorted(frame.round_id.unique().tolist())
    if rounds!=list(range(1,len(rounds)+1)) or not 1<=len(rounds)<=100:
        raise ValueError("Rounds must be contiguous and start at 1")
    if len(frame)!=60*len(rounds):
        raise ValueError("Each round must contain five scenarios, four methods and three groups")
    for _,part in frame.groupby(["scenario_id","round_id"]):
        if len(part)!=12 or set(zip(part.group,part.method))!={(g,m) for g in GROUPS for m in METHODS}:
            raise ValueError("Incomplete method/group combinations")
    learned=frame[frame.method.ne("oracle")]
    if not np.isfinite(learned[["profit","profit_ratio","regret","price_mae","price_bias","demand_mae","demand_bias"]].to_numpy(float)).all():
        raise ValueError("Nonfinite learned-method metrics")
    return len(rounds)


def write_outputs(frame,output,provenance):
    rounds=validate_metrics(frame)
    output.mkdir(parents=True,exist_ok=True)
    summary=summaries(frame)
    paired=paired_differences(frame)
    frame.to_csv(output/"metrics_per_round.csv",index=False)
    summary.to_csv(output/"metrics_summary.csv",index=False)
    paired.to_csv(output/"paired_differences.csv",index=False)
    # Compact plotting values retain explicit units and model names.
    selected=summary[summary.metric.isin(["demand_mae","profit_ratio","price_mae","regret","oof_recovery_fit_seconds"])
                     &summary.method.isin(["censoring_aware","censored_poisson"])&summary.group.eq("Overall")].copy()
    selected.to_csv(output/"plot_data.csv",index=False)
    aware=frame[frame.method.eq("censoring_aware")]
    cols=["r_actual","zero_inventory_rate","zero_inventory_share_censored","n_censored","n_recovery_common"]
    aware.groupby(["scenario_id","group"],sort=False)[cols].mean().reset_index().to_csv(output/"data_quality_summary.csv",index=False)
    write_json(output/"summary_manifest.json",{"experiment":"E4.1","scenarios":list(SCENARIOS),
        "rounds_per_scenario":rounds,"metric_rows":len(frame),"ci_method":"estimate +/- 1.96*SE, final E4.1 convention",
        "profit_ratio":"ratio of mean profits with paired influence-function SE","provenance":provenance})
    return summary


def summarize_results(output,rounds,export_predictions=False):
    manifest=json.loads((output/"run_manifest.json").read_text())
    rows,fits=[],[]
    oracle={}
    for sid in SCENARIOS:
        for rep in range(1,rounds+1):
            p,_,entries,diag,meta=load_checkpoint(output/"rounds"/sid/f"{rep:03}.npz",manifest["run_signature"])
            if (meta["scenario_id"],meta["round_id"])!=(sid,rep):
                raise ValueError("Checkpoint path and metadata disagree")
            if rep in oracle:
                np.testing.assert_array_equal(oracle[rep],p[0])
            else:
                oracle[rep]=p[0]
            rows.extend(entries)
            for stage,fit in [("full",diag["cp_full_fit"]),*[("oof",v) for v in diag["cp_oof_fits"]]]:
                fitted=dict(fit)
                theta=fitted.pop("theta")
                fits.append({"scenario_id":sid,"round_id":rep,"stage":stage,
                             **{f"theta_{i}":value for i,value in enumerate(theta)},**fitted})
    write_outputs(pd.DataFrame(rows),output,{"kind":"trained_checkpoints","run_signature":manifest["run_signature"]})
    pd.DataFrame(fits).to_csv(output/"cp_fit_diagnostics.csv",index=False)
    if export_predictions:
        directory=output/"predictions"
        directory.mkdir(exist_ok=True)
        for index,method in enumerate(METHODS):
            with gzip.open(directory/(method+".csv.gz"),"wt",encoding="utf-8",newline="") as stream:
                writer=csv.writer(stream)
                writer.writerow(["scenario_id","round_id","method","sample_id","price"])
                for sid in SCENARIOS:
                    for rep in range(1,rounds+1):
                        p,*_=load_checkpoint(output/"rounds"/sid/f"{rep:03}.npz",manifest["run_signature"])
                        writer.writerows((sid,rep,method,i,float(value)) for i,value in enumerate(p[index]))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--rounds",type=int,default=100)
    parser.add_argument("--metrics",type=Path,help="Summarize an explicit table without training")
    parser.add_argument("--predictions",action="store_true")
    args=parser.parse_args(argv)
    if args.metrics:
        if args.predictions or args.output.resolve()==args.metrics.resolve().parent:
            parser.error("Imported metrics need a separate output directory and cannot export quotes")
        frame=pd.read_csv(args.metrics,float_precision="round_trip")
        write_outputs(frame,args.output,{"kind":"imported_metric_table","source_sha256":digest(args.metrics)})
    else:
        summarize_results(args.output,args.rounds,args.predictions)
    print(f"E4.1 summary written to {args.output}")


if __name__=="__main__":
    main()
