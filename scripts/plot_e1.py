"""E1 的主图：C − B 随截断率变化。

    python scripts/plot_e1.py
输出 results/E1/e1_gap.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pricing_sim.scenarios import EXPERIMENTS, SCENARIOS  # noqa: E402

# 优先用系统里的中文字体，没有就退回英文标注
CJK = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "WenQuanYi Zen Hei"]
for name in CJK:
    try:
        matplotlib.font_manager.findfont(name, fallback_to_default=False)
        plt.rcParams["font.sans-serif"] = [name]
        plt.rcParams["axes.unicode_minus"] = False
        CHINESE = True
        break
    except Exception:
        continue
else:
    CHINESE = False

ZH = (lambda hi, lo: hi) if CHINESE else (lambda hi, lo: lo)


def main() -> int:
    results = ROOT / "results" / "E1"
    table = pd.read_csv(results / "summary.csv")
    order = list(EXPERIMENTS["E1"])
    table = table.set_index("scenario").loc[order].reset_index()
    rate = np.array([SCENARIOS[s].low for s in table.scenario], float)
    gap = table.gap.to_numpy() * 1.0
    se = table.gap_se.to_numpy()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=160)

    ax = axes[0]
    ax.axhline(0, color="0.35", lw=1, zorder=1)
    ax.errorbar(rate, gap, yerr=1.96 * se, fmt="o-", color="#1f4e79",
                ecolor="#7fa6c9", elinewidth=2, capsize=4, ms=6, lw=1.8, zorder=3)
    for x, y, t in zip(rate, gap, table.gap_t):
        ax.annotate(f"{y:+.2f}\n(t={t:+.1f})", (x, y), textcoords="offset points",
                    xytext=(0, 12 if y >= 0 else -26), ha="center", fontsize=7.5,
                    color="#1f4e79")
    ax.set_xlabel(ZH("截断率 r（%）", "censoring rate r (%)"))
    ax.set_ylabel(ZH("C − B（百分点）", "C - B (pp)"))
    ax.set_title(ZH("修正的价值随截断率下降并转负", "value of correction falls and turns negative"),
                 fontsize=11)
    ax.set_xticks(rate)
    ax.grid(alpha=0.25, ls=":")
    ax.set_ylim(min(gap) - 0.35, max(gap) + 0.35)

    ax = axes[1]
    ax.plot(rate, table.naive, "o-", ms=5, lw=1.6, label="naïve")
    ax.plot(rate, table.aware, "s-", ms=5, lw=1.6, label="censoring-aware")
    ax.set_xlabel(ZH("截断率 r（%）", "censoring rate r (%)"))
    ax.set_ylabel(ZH("利润实现率（%，相对 Oracle）", "profit ratio (%)"))
    ax.set_title(ZH("两个方法都在退化，aware 更快", "both degrade; aware faster"), fontsize=11)
    ax.set_xticks(rate)
    ax.grid(alpha=0.25, ls=":")
    ax.legend(frameon=False, fontsize=9)

    fig.tight_layout()
    out = results / "e1_gap.png"
    fig.savefig(out, bbox_inches="tight")
    print(f"已写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
