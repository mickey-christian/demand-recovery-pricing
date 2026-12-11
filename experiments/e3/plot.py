"""Generate E3 figures from numeric outputs; no hand-entered result cells."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
import numpy as np
import pandas as pd

from .common import SCENARIOS, GRID, GROUPS


def generate_figures(output: Path):
    matrix = pd.read_csv(output/"matrix.csv", float_precision="round_trip")
    matrix = matrix[matrix.method.eq("censoring_aware")]
    if len(matrix) != 27 or set(matrix.scenario_id) != set(SCENARIOS):
        raise ValueError("Figures require all nine E3 scenarios and all three groups")
    counts = matrix.n_rounds.unique()
    if len(counts) != 1:
        raise ValueError("Heatmap cells must have the same number of rounds")
    n = int(counts[0])
    directory = output/"figures"
    directory.mkdir(exist_ok=True)
    navy, muted = "#19364D", "#536B7B"
    blue = LinearSegmentedColormap.from_list("E3blue",["#F0F6F8","#B4D3DE","#568DA6","#214E65"])
    orange = LinearSegmentedColormap.from_list("E3orange",["#FCF6EF","#EAD2B9","#CA9672","#85543C"])
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"text.color":navy,
                         "axes.labelcolor":muted,"xtick.color":muted,"ytick.color":muted,
                         "figure.facecolor":"white","savefig.facecolor":"white",
                         "svg.fonttype":"none"})
    names={"Overall":"Whole market","Low":"Low group","High":"High group"}

    def values(metric, group):
        part=matrix[matrix.group.eq(group)].set_index("scenario_id")
        result=np.array([[part.loc[sid,metric] for sid in row] for row in GRID])
        if not np.isfinite(result).all():
            raise ValueError(f"Nonfinite heatmap: {metric}/{group}")
        return result

    def limits(metric):
        result=np.concatenate([values(metric,g).ravel() for g in GROUPS])
        lo,hi=float(result.min()),float(result.max())
        return Normalize(lo,hi if hi>lo else lo+1e-8)

    def heatmap(ax, a, norm, cmap, digits, show_y):
        im=ax.imshow(a,cmap=cmap,norm=norm,aspect="auto")
        ax.set_xticks(range(3),["0","10","20"])
        ax.set_yticks(range(3),["30","50","70"] if show_y else ["","",""])
        ax.tick_params(length=0,pad=7)
        ax.set_xlabel("Imbalance g (pp)",labelpad=7)
        if show_y:
            ax.set_ylabel("Overall censoring r (%)",labelpad=9)
        ax.spines[:].set_visible(False)
        for boundary in (.5,1.5):
            ax.axhline(boundary,color="white",lw=2)
            ax.axvline(boundary,color="white",lw=2)
        for i,j in np.ndindex(3,3):
            color="white" if norm(a[i,j])>.64 else navy
            ax.text(j,i,f"{a[i,j]:.{digits}f}",ha="center",va="center",color=color,fontsize=12)
        return im

    def save(fig,name):
        fig.savefig(directory/(name+".png"),dpi=240,bbox_inches="tight")
        fig.savefig(directory/(name+".svg"),bbox_inches="tight")
        plt.close(fig)

    fig,axes=plt.subplots(1,3,figsize=(11,3.5),layout="constrained")
    norm=limits("demand_mae")
    for i,(ax,g) in enumerate(zip(axes,GROUPS)):
        im=heatmap(ax,values("demand_mae",g),norm,blue,3,i==0)
        ax.set_title(names[g],pad=12)
    fig.colorbar(im,ax=axes,shrink=.82,label="Demand recovery MAE (units)",pad=.03)
    fig.suptitle(f"E3 · Out-of-fold RSF demand recovery ({n} rounds per cell)",fontsize=14,y=1.06)
    save(fig,"E3_demand_recovery")

    fig,axes=plt.subplots(2,3,figsize=(11,6.4),layout="constrained")
    for row,(metric,title,cmap,digits) in enumerate([
            ("regret","Profit loss per test record",blue,3),
            ("price_mae","Pricing MAE (price units)",orange,3)]):
        norm=limits(metric)
        for i,g in enumerate(GROUPS):
            im=heatmap(axes[row,i],values(metric,g),norm,cmap,digits,i==0)
            axes[row,i].set_title(names[g],pad=10)
        fig.colorbar(im,ax=axes[row,:],shrink=.82,label=title,pad=.03)
    fig.suptitle(f"E3 · RSF + DR pricing outcomes ({n} rounds per cell)",fontsize=14,y=1.03)
    save(fig,"E3_pricing_outcomes")

    contribution=pd.read_csv(output/"profit_contributions.csv",float_precision="round_trip").set_index("group").loc[list(GROUPS)]
    fig,ax=plt.subplots(figsize=(8.1,3.8),layout="constrained")
    y=contribution["mean"].to_numpy()
    x=np.arange(3)
    ax.bar(x,y,color=["#244F67","#4C8CA3","#C29676"],width=.58)
    if n>1:
        ax.errorbar(x,y,yerr=np.stack([y-contribution.ci95_low,contribution.ci95_high-y]),
                    fmt="none",ecolor=navy,capsize=5,lw=1.25)
    ax.axhline(0,color="#8FA2AF",lw=.9)
    ax.set_xticks(x,[names[g] for g in GROUPS])
    ax.set_ylabel("Contribution to whole-market profit gain")
    ax.set_title("70% overall censoring: imbalance g = 10 to 20",loc="left",fontsize=13,pad=17)
    ax.text(0,1.01,"S12 (60/80) to S13 (50/90). Positive values mean less profit loss.",
            transform=ax.transAxes,color=muted,fontsize=9)
    ax.spines[["top","right"]].set_visible(False)
    save(fig,"E3_profit_contributions")
    print(f"E3 figures written to {directory}")


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True,help="Directory containing the E3 summary CSVs")
    args=parser.parse_args(argv)
    generate_figures(args.output)


if __name__=="__main__":
    main()
