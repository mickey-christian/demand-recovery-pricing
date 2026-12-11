"""E3 statistics from checkpoints or an explicitly supplied per-round table."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from .common import SCENARIOS, GRID, GROUPS, METHODS, PRIMARY_METRICS, load_checkpoint, write_json


def estimate(value, contributions):
    observations = np.asarray(contributions, dtype=float)
    observations = observations[np.isfinite(observations)]
    n = len(observations)
    se = float(observations.std(ddof=1)/np.sqrt(n)) if n > 1 else np.nan
    half = float(t.ppf(.975, n-1)*se) if n > 1 else np.nan
    return {"mean": float(value), "se": se, "ci95_low": float(value-half),
            "ci95_high": float(value+half), "n_rounds": n}


def validate_metrics(frame):
    required = {"scenario_id", "round_id", "group", "method", "n_identified", *PRIMARY_METRICS}
    if not required.issubset(frame.columns):
        raise ValueError(f"Missing metric columns: {required-set(frame.columns)}")
    if set(frame.scenario_id) != set(SCENARIOS):
        raise ValueError("Exactly the nine E3 scenarios are required")
    if frame.duplicated(["scenario_id", "round_id", "group", "method"]).any():
        raise ValueError("Duplicate per-round observations")
    rounds = sorted(frame.round_id.unique().tolist())
    if rounds != list(range(1, len(rounds)+1)) or not 1 <= len(rounds) <= 100:
        raise ValueError("Rounds must be contiguous, starting at 1")
    expected = {(g, m) for g in GROUPS for m in METHODS}
    for _, part in frame.groupby(["scenario_id", "round_id"]):
        if len(part) != 9 or set(zip(part.group, part.method)) != expected:
            raise ValueError("Each scenario-round must include all three methods and all three groups")
    for sid in SCENARIOS:
        if sorted(frame.loc[frame.scenario_id.eq(sid), "round_id"].unique()) != rounds:
            raise ValueError("Scenarios have different round sets")
    numeric = frame.loc[frame.method.ne("oracle"), list(PRIMARY_METRICS)].to_numpy(float)
    if not np.isfinite(numeric).all():
        raise ValueError("Nonfinite primary model metrics")
    if not np.isfinite(frame[["profit", "profit_ratio", "regret", "price_mae", "price_bias"]].to_numpy(float)).all():
        raise ValueError("Nonfinite pricing metrics")
    return len(rounds)


def statistics(frame):
    validate_metrics(frame)
    summary, paired = [], []
    for sid in SCENARIOS:
        for group in GROUPS:
            part = frame[frame.scenario_id.eq(sid)&frame.group.eq(group)]
            by_method = {m:part[part.method.eq(m)].sort_values("round_id") for m in METHODS}
            oracle = by_method["oracle"].profit.to_numpy()
            for method in METHODS:
                for metric in PRIMARY_METRICS:
                    values = by_method[method][metric].dropna().to_numpy()
                    if len(values) == 0:
                        continue
                    if metric == "profit_ratio":
                        profit = by_method[method].profit.to_numpy()
                        value = profit.mean()/oracle.mean()
                        influence = (profit-value*oracle)/oracle.mean()
                    else:
                        value, influence = values.mean(), values
                    summary.append({"scenario_id":sid, "group":group, "method":method,
                                    "metric":metric, **estimate(value, influence)})
            for metric in ("profit", "profit_ratio", "regret", "price_mae", "demand_mae"):
                source = "profit" if metric == "profit_ratio" else metric
                difference = by_method["censoring_aware"][source].to_numpy()-by_method["naive"][source].to_numpy()
                if metric == "profit_ratio":
                    ratio = difference.mean()/oracle.mean()
                    value = ratio*100
                    influence = (difference-ratio*oracle)/oracle.mean()*100
                    key = "profit_ratio_pp"
                else:
                    value, influence, key = difference.mean(), difference, metric
                paired.append({"scenario_id":sid,"group":group,"contrast":"RSF − Naive",
                               "metric":key,**estimate(value, influence)})
    return pd.DataFrame(summary), pd.DataFrame(paired)


def write_outputs(frame, output: Path, provenance: dict):
    rounds = validate_metrics(frame)
    output.mkdir(parents=True, exist_ok=True)
    summary, paired = statistics(frame)
    summary.to_csv(output/"metrics_summary.csv", index=False)
    paired.to_csv(output/"paired_differences.csv", index=False)
    frame.to_csv(output/"metrics_per_round.csv", index=False)
    lookup = summary.set_index(["scenario_id", "group", "method", "metric"])
    matrix=[]
    for i,row in enumerate(GRID):
        for j,sid in enumerate(row):
            r,g=(30,50,70)[i],(0,10,20)[j]
            for group in GROUPS:
                for method in METHODS:
                    item={"scenario_id":sid,"overall_target_pct":r,"imbalance_pp":g,
                          "target_low_pct":r-g,"target_high_pct":r+g,"group":group,"method":method,
                          "n_rounds":rounds}
                    for metric in PRIMARY_METRICS:
                        key=(sid,group,method,metric)
                        for statistic in ("mean","ci95_low","ci95_high"):
                            item[metric+("" if statistic=="mean" else "_"+statistic)] = (
                                lookup.loc[key,statistic] if key in lookup.index else np.nan)
                    matrix.append(item)
    pd.DataFrame(matrix).to_csv(output/"matrix.csv",index=False)
    changes=[]
    aware=frame[frame.method.eq("censoring_aware")]
    for group in GROUPS:
        part=aware[aware.group.eq(group)]
        a=part[part.scenario_id.eq("S12")].sort_values("round_id")
        b=part[part.scenario_id.eq("S13")].sort_values("round_id")
        for metric in ("demand_mae","price_mae","regret","price_bias","price_mean"):
            d=b[metric].to_numpy()-a[metric].to_numpy()
            changes.append({"from_scenario":"S12","to_scenario":"S13","group":group,"metric":metric,
                            "before":float(a[metric].mean()),"after":float(b[metric].mean()),
                            **estimate(d.mean(),d)})
    changes=pd.DataFrame(changes)
    changes.to_csv(output/"group_changes.csv",index=False)
    contributions=[]
    for group in GROUPS:
        part=aware[aware.group.eq(group)]
        a=part[part.scenario_id.eq("S12")].sort_values("round_id").regret.to_numpy()
        b=part[part.scenario_id.eq("S13")].sort_values("round_id").regret.to_numpy()
        weight=1 if group=="Overall" else .5
        gain=(a-b)*weight
        contributions.append({"from_scenario":"S12","to_scenario":"S13","group":group,
                              "test_weight":weight,"metric":"contribution_to_whole_market_profit_gain",
                              **estimate(gain.mean(),gain)})
    contributions=pd.DataFrame(contributions)
    contributions.to_csv(output/"profit_contributions.csv",index=False)
    np.testing.assert_allclose(contributions.loc[contributions.group.ne("Overall"),"mean"].sum(),
                               contributions.loc[contributions.group.eq("Overall"),"mean"].iloc[0],rtol=0,atol=1e-12)
    quality_columns=[c for c in ("r_actual","r_low_actual","r_high_actual","zero_inventory_rate",
                     "zero_inventory_share_censored","inventory_le_one_share_censored","n_censored","n_identified") if c in frame]
    quality=aware.groupby(["scenario_id","group"],sort=False)[quality_columns].mean().reset_index()
    quality.to_csv(output/"data_quality_summary.csv",index=False)
    write_json(output/"summary_manifest.json", {"experiment":"E3","scenarios":list(SCENARIOS),
               "completed_rounds":rounds,"metric_rows":len(frame),"summary_rows":len(summary),
               "ci_method":"Student t, estimate +/- t(0.975,n-1)*SE; matches the original E3 archive",
               "profit_ratio":"ratio of mean profits; influence-function SE",
               "recovery_population":"same held-out censored observations identifiable by RSF and Naive",
               "provenance":provenance})
    return summary


def summarize_results(output: Path, rounds: int, export_predictions=False):
    manifest=json.loads((output/"run_manifest.json").read_text(encoding="utf-8"))
    rows=[]
    oracle_by_round={}
    for sid in SCENARIOS:
        for rep in range(1,rounds+1):
            p,_,metadata,metrics=load_checkpoint(output/"rounds"/sid/f"{rep:03}.npz",manifest["run_signature"])
            if (metadata["scenario_id"],metadata["round_id"]) != (sid,rep):
                raise ValueError("Checkpoint path and internal identifiers differ")
            if rep in oracle_by_round:
                np.testing.assert_array_equal(p[:,0],oracle_by_round[rep])
            else:
                oracle_by_round[rep]=p[:,0]
            rows.extend(metrics)
    write_outputs(pd.DataFrame(rows),output,{"kind":"trained_checkpoints","run_signature":manifest["run_signature"]})
    if export_predictions:
        directory=output/"predictions"
        directory.mkdir(exist_ok=True)
        for index,method in enumerate(METHODS):
            path=directory/(method+".csv.gz")
            with gzip.open(path,"wt",encoding="utf-8",newline="") as stream:
                writer=csv.writer(stream)
                writer.writerow(["scenario_id","round_id","method","sample_id","price"])
                for sid in SCENARIOS:
                    for rep in range(1,rounds+1):
                        p,_,_,_=load_checkpoint(output/"rounds"/sid/f"{rep:03}.npz",manifest["run_signature"])
                        writer.writerows((sid,rep,method,i,float(value)) for i,value in enumerate(p[:,index]))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--metrics",type=Path,help="Summarize an explicit table without fitting any models")
    parser.add_argument("--rounds",type=int,default=100)
    parser.add_argument("--predictions",action="store_true",help="Also export the common five-column quote CSVs from checkpoints")
    args=parser.parse_args(argv)
    if args.metrics:
        if args.predictions:
            parser.error("Prediction export needs checkpoints, not only a metric table")
        if args.output.resolve()==args.metrics.resolve().parent:
            parser.error("Use a separate output directory for an imported table")
        frame=pd.read_csv(args.metrics,float_precision="round_trip")
        from .common import digest
        write_outputs(frame,args.output,{"kind":"imported_metric_table","sha256":digest(args.metrics)})
    else:
        summarize_results(args.output,args.rounds,args.predictions)
    print(f"E3 summary written to {args.output}")


if __name__=="__main__":
    main()
