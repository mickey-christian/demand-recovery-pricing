"""Run the five Poisson E4.1 scenarios; no E3 result folders are required."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
from time import monotonic

from joblib import parallel_backend
import numpy as np
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from .adapter import CensoredPoissonDR
from .demand import CensoredPoissonDemand
from .common import (ROOT, MODULE, SCENARIOS, METHODS, GROUPS, check_base, json_digest,
                     load_checkpoint, module_hashes, runtime_versions, write_json)
from .data import E41Data

DATA = CONFIG = OUTPUT = SIGNATURE = None


def recovery_errors(train, config):
    from pricing_sim.scenarios import MASTER_SEED
    from pricing_sim.survival import SurvivalForest
    from scripts.recovery_oof import _estimate
    a=config["algorithm"]
    errors={m:np.full(len(train),np.nan) for m in METHODS[1:]}
    timings={"censoring_aware":0.,"censored_poisson":0.}
    fits=[]
    for fold,(fit,held) in enumerate(KFold(3,shuffle=True,random_state=MASTER_SEED).split(train)):
        heldout=train.iloc[held]
        censored=heldout.delta.to_numpy()==0
        models={"censoring_aware":SurvivalForest(a["survival_forest_trees"],a["survival_min_leaf"],MASTER_SEED,
                    demand_max=a["demand_max"],tail=a["survival_tail"]),
                "censored_poisson":CensoredPoissonDemand(config)}
        reference=None
        for method,model in models.items():
            started=monotonic()
            model.fit(train.iloc[fit])
            timings[method]+=monotonic()-started
            estimate,truth=_estimate(model,heldout,config)
            if reference is None:
                reference=truth
            else:
                np.testing.assert_array_equal(reference,truth)
            errors[method][held[censored]]=estimate-truth
        errors["naive"][held[censored]]=heldout.sales.to_numpy()[censored]-reference
        fits.append({"fold":fold,**models["censored_poisson"].diagnostics})
    return errors,timings,fits


def initialize(data_root,data_source,output,signature):
    global DATA,CONFIG,OUTPUT,SIGNATURE
    from pricing_sim.data_store import load_config
    DATA=E41Data(data_root,data_source)
    CONFIG=load_config(ROOT/"config/paper.yaml")
    OUTPUT,SIGNATURE=Path(output),signature


def checkpoint(sid,rep):
    return OUTPUT/"rounds"/sid/f"{rep:03}.npz"


def run_cell(sid,rep,test,oracle):
    from pricing_sim.api import check_inputs,check_prices
    from pricing_sim.evaluation import evaluate_any,per_run_metrics_any
    from pricing_sim.learning import PricingPipeline
    from pricing_sim.scenarios import group_of
    from run_scenario import seed_for
    started=monotonic()
    train=DATA.train(sid,rep)
    check_inputs(train=train,test=test)
    state=tuple(test[c].to_numpy() for c in ("x1","x2","inventory"))
    seed=seed_for(sid,rep)
    prices={"oracle":oracle}
    fitted,fit_times={},{}
    cache=None
    for mode in METHODS[1:3]:
        start=monotonic()
        model=PricingPipeline(CONFIG,mode,seed).fit(train,density_cache=cache)
        cache=model.density_cache
        prices[mode]=check_prices(model.predict_price(*state),len(test))
        fitted[mode]=model
        fit_times[mode]=monotonic()-start
    start=monotonic()
    cp=CensoredPoissonDR().fit(train,CONFIG,seed,density_cache=cache)
    prices[cp.name]=cp.predict_price(test)
    fitted[cp.name]=cp.pipeline
    fit_times[cp.name]=monotonic()-start
    predicted=evaluate_any(test,prices,CONFIG)
    errors,recovery_times,fold_fits=recovery_errors(train,CONFIG)
    common=np.logical_and.reduce([np.isfinite(errors[m]) for m in METHODS[1:]])
    train_groups,test_groups=group_of(train.x1,train.x2),group_of(test.x1,test.x2)
    censored=train.delta.to_numpy()==0
    zero=train.inventory.to_numpy()==0
    rates={g:float(censored[train_groups==g].mean()) for g in GROUPS[1:]}
    q_errors={}
    q_frame=test.copy()
    q_frame["price"]=oracle
    for method,model in fitted.items():
        q_errors[method]=model.predict_q(q_frame)-predicted.profit_oracle.to_numpy()
    rows=[]
    for group in GROUPS:
        training=np.ones(len(train),bool) if group=="Overall" else train_groups==group
        testing=np.ones(len(test),bool) if group=="Overall" else test_groups==group
        primary=common&training
        n_censored=int((training&censored).sum())
        if not primary.any() or not n_censored:
            raise ValueError("No common identifiable censored records")
        part=predicted.loc[testing]
        for entry in per_run_metrics_any(part,rep,METHODS):
            method=entry["method"]
            available=training&np.isfinite(errors[method]) if method in errors else None
            rows.append({"scenario_id":sid,"market":"poisson","round_id":rep,"method":method,"group":group,
                "fit_seed":seed,"n_train":int(training.sum()),"n_test":int(testing.sum()),
                "profit":entry["average_expected_profit"],"profit_ratio":entry["performance_ratio"],
                "regret":entry["regret"],"price_mae":entry["price_mae"],"price_bias":entry["price_bias"],
                "price_mean":float(part["price_"+method].mean()),
                "q_mae":float(np.abs(q_errors[method][testing]).mean()) if method in fitted else 0.,
                "q_evaluation":"shared_oracle_price",
                "demand_mae":float(np.abs(errors[method][primary]).mean()) if method in errors else None,
                "demand_bias":float(errors[method][primary].mean()) if method in errors else None,
                "demand_mae_available":float(np.abs(errors[method][available]).mean()) if method in errors else None,
                "n_censored":n_censored,"n_recovery_common":int(primary.sum()),
                "n_identified":int(available.sum()) if method in errors else None,
                "recovery_coverage":float(available.sum()/n_censored) if method in errors else None,
                "r_actual":float(censored[training].mean()),"r_low_actual":rates["Low"],"r_high_actual":rates["High"],
                "zero_inventory_rate":float(zero[training].mean()),
                "zero_inventory_share_censored":float(zero[training&censored].mean()),
                "fit_seconds":fit_times.get(method),"oof_recovery_fit_seconds":recovery_times.get(method),
                "pricing_source":"E41_fit"})
    metadata={"scenario_id":sid,"round_id":rep,"run_signature":SIGNATURE}
    diagnostics={"cp_full_fit":cp.demand.diagnostics,"cp_oof_fits":fold_fits,
                 "q_repeats":cp.pipeline.diagnostics["q_repeats"],"duration_seconds":monotonic()-started}
    target=checkpoint(sid,rep)
    if target.exists():
        raise FileExistsError(target)
    temporary=target.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream,prices=np.stack([prices[m] for m in METHODS]),errors=np.stack([errors[m] for m in METHODS[1:]]),
            metrics=json.dumps(rows,allow_nan=False),diagnostics=json.dumps(diagnostics,allow_nan=False),
            metadata=json.dumps(metadata,allow_nan=False))
    temporary.replace(target)
    load_checkpoint(target,SIGNATURE)
    print(f"{sid} round={rep:03} complete, {monotonic()-started:.2f}s, CP converged",flush=True)


def run_round(rep):
    from pricing_sim.learning import OraclePricing
    pending=[]
    for sid in SCENARIOS:
        target=checkpoint(sid,rep)
        if target.exists():
            load_checkpoint(target,SIGNATURE)
        else:
            pending.append(sid)
    if pending:
        with parallel_backend("sequential"),threadpool_limits(limits=1):
            test=DATA.test(rep)
            oracle=OraclePricing(CONFIG).predict_price(test.x1.to_numpy(),test.x2.to_numpy(),test.inventory.to_numpy())
            for sid in pending:
                run_cell(sid,rep,test,oracle)
    return len(pending)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds",type=int,default=100)
    parser.add_argument("--workers",type=int,default=5)
    parser.add_argument("--data",type=Path)
    parser.add_argument("--data-source",choices=("auto","csv","generator"),default="auto")
    parser.add_argument("--output",type=Path,default=ROOT/"results/e41")
    args=parser.parse_args(argv)
    if not 1<=args.rounds<=100 or args.workers<1:
        parser.error("rounds must be 1..100 and workers positive")
    base=check_base()
    data=E41Data(args.data,args.data_source)
    output=args.output.resolve()
    if output==ROOT or any(p==output or p in output.parents for p in (ROOT/"data",ROOT/"config",ROOT/"pricing_sim",ROOT/"experiments")):
        parser.error("Output must be a separate results directory")
    spec={"experiment":"E4.1","schema_version":1,"scenarios":list(SCENARIOS),"formal_rounds":100,"recovery_folds":3,
          "base_zip_sha256":base["zip_sha256"],"base_shared_digest":base["shared_digest"],"config_sha256":base["config_sha256"],
          "data":data.identity,"module_code_sha256":module_hashes(),"runtime":runtime_versions()}
    signature=json_digest(spec)
    manifest={**spec,"run_signature":signature}
    output.mkdir(parents=True,exist_ok=True)
    path=output/"run_manifest.json"
    if path.exists():
        if json.loads(path.read_text())!=manifest:
            raise ValueError("Output belongs to another dataset, base, module or environment")
    elif any(output.iterdir()):
        raise ValueError("Nonempty output directory has no compatible E4.1 manifest")
    else:
        write_json(path,manifest)
    for sid in SCENARIOS:
        (output/"rounds"/sid).mkdir(parents=True,exist_ok=True)
    initialize(args.data,args.data_source,output,signature)
    print(f"E4.1: five Poisson scenarios, rounds 1..{args.rounds}, data_source={data.source}",flush=True)
    if spec["runtime"]!=json.loads((MODULE/"reference/base_v4.json").read_text())["tested_runtime"]:
        print("Runtime differs from reference; versions recorded in run_manifest.json",flush=True)
    if args.workers==1:
        for rep in range(1,args.rounds+1):
            print(f"ROUND {rep:03}: all five present ({run_round(rep)} newly trained)",flush=True)
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers,args.rounds),initializer=initialize,
                    initargs=(args.data,args.data_source,output,signature)) as pool:
            jobs={pool.submit(run_round,r):r for r in range(1,args.rounds+1)}
            for job in as_completed(jobs):
                print(f"ROUND {jobs[job]:03}: all five present ({job.result()} newly trained)",flush=True)
    from .summarize import summarize_results
    from .plot import generate_figures
    from .check import check_results
    summarize_results(output,args.rounds)
    generate_figures(output)
    write_json(output/"validation.json",check_results(output,DATA))
    print(f"COMPLETE: {5*args.rounds} cells, {60*args.rounds} metric rows. {output}",flush=True)


if __name__=="__main__":
    main()
