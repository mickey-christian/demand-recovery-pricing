"""E4.1 figures, using only five-scenario numeric result tables."""
from __future__ import annotations
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .common import SCENARIOS,TARGETS


def generate_figures(output):
    summary=pd.read_csv(output/"metrics_summary.csv",float_precision="round_trip")
    directory=output/"figures"
    directory.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"text.color":"#19364D",
        "axes.labelcolor":"#19364D","axes.spines.top":False,"axes.spines.right":False,"svg.fonttype":"none"})
    names={"censoring_aware":"RSF","censored_poisson":"CP","naive":"Naive"}
    colors={"censoring_aware":"#275E7A","censored_poisson":"#BB704C","naive":"#8899A3"}
    definitions=[("demand_mae","Demand recovery MAE (units)",1.),
                 ("profit_ratio","Profit ratio (%)",100.),("price_mae","Pricing MAE (price units)",1.),
                 ("oof_recovery_fit_seconds","Average demand-model fit time (seconds)",1/3)]
    for metric,label,scale in definitions:
        fig,ax=plt.subplots(figsize=(7.2,4.0),layout="constrained")
        methods=["censoring_aware","censored_poisson"]
        for i,method in enumerate(methods):
            part=summary[summary.group.eq("Overall")&summary.method.eq(method)&summary.metric.eq(metric)].set_index("scenario_id").loc[list(SCENARIOS)]
            y=part.value.to_numpy()*scale
            x=np.arange(5)+(i-.5)*.13
            errors=np.stack([part.value-part.ci95_low,part.ci95_high-part.value])*scale
            if np.isfinite(errors).all():
                ax.errorbar(x,y,yerr=errors,marker="o",capsize=4,lw=1.5,color=colors[method],label=names[method])
            else:
                ax.plot(x,y,marker="o",color=colors[method],label=names[method])
        ax.set_xticks(range(5),[f"{a}/{b}" for a,b in TARGETS])
        ax.set_xlabel("Target Low / High censoring (%)")
        ax.set_ylabel(label)
        ax.set_title("E4.1 · Poisson demand: RSF versus CP",loc="left",pad=15,fontsize=12)
        ax.grid(axis="y",alpha=.18)
        ax.legend(frameon=False)
        if metric in ("demand_mae","oof_recovery_fit_seconds"):
            ax.set_ylim(bottom=0)
        if metric=="oof_recovery_fit_seconds":
            ax.text(0,-.24,"Three held-out fit times / 3. Excludes downstream pricing; observed timings.",
                    transform=ax.transAxes,fontsize=8,color="#657887")
        for extension in ("png","svg"):
            fig.savefig(directory/f"E41_{metric}.{extension}",dpi=230,bbox_inches="tight")
        plt.close(fig)
    print(f"E4.1 figures written to {directory}")


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args(argv)
    generate_figures(args.output)


if __name__=="__main__":
    main()
