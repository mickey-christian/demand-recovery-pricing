# 改动清单：从 E0 baseline 到「论文原口径」版本

每条都写：**原作怎么做 → 本仓库怎么做 → 为什么 → 怎么验**。

---

## 1. 截断指示符改成论文 §3.1.2 的口径（核心）

**原作**：`delta = 1(sales < inventory)`，同值 D = Y 记为截断（论文 §2.2 口径）。

**本仓库**：`delta = 1(D <= inventory)`，同值记为「需求已完整观测」。

**为什么**：论文 Lemma 4 的恢复式 `S + ∫ H(t)/H(S) dt` 算的是 `E[D | D > Y]`。
如果 Δ = 1(D < Y)，那么 Δ = 0 覆盖的是 `D ≥ Y`，需要的是 `E[D | D ≥ Y]`——两者
差在同值那一格的概率质量上。要保留论文公式不动，Δ 就必须跟着改成 §3.1.2 的定义。
论文自己在这两处是不一致的；本仓库选了与公式配套的那一侧。

**代价（必须说清）**：`S = Y` 时，真实企业分不清「刚好卖完」和「缺货」。
把它标成「已观测」等于在仿真里偷看了 D。这个代价是可量化的，见 `pricing_sim/diagnostics.py`：

- `audit()` 报告 `n_ties_revealed`（靠偷看 D 才判得出来的记录数）
  与 `share_of_sold_out_revealed`（占售罄记录的比例）；
- `convention_gap()` 报告两套口径在这批数据上会翻转多少条、截断率差多少。

**怎么验**：`tests/test_convention.py`

---

## 2. 积分上界改成配置常量 `demand_max`，不再用观测最大值

**原作**：

```python
numer = np.array([row[t:forest.max_time].sum() for row, t in zip(sf, s)])
denom = sf[np.arange(len(s)), np.minimum(s, forest.max_time)]
```

`max_time` 是**训练集**里销量的最大值。当测试记录的 `S ≥ max_time` 时切片为空，
`numer = 0`，`extra = 0`，恢复值被原样退回成 `S`——等于断言「这条售罄记录没有
任何未满足需求」。而且 `S == max_time` 时同样触发，恢复值出现一个整单位的塌陷。

**本仓库**：

- `SurvivalForest(demand_max=50)`，生存曲线统一输出到 `demand_max`；
- 求和用后缀和：`numer = Σ_{t=S}^{Dmax-1} H(t)`，最后一格不再被丢掉；
- `S ≥ demand_max` 直接抛错，不返回 0。

**为什么**：论文 Assumption 3(b) 本来就假设存在已知上界 `D_max`，集成式也写成
`∫_S^{Dmax}`。把上界做成常量既贴合原文，又让估计量在整个测试范围上有定义。

**怎么验**：`tests/test_survival.py::test_no_collapse_and_monotone_recovery_near_the_top`
与 `::test_records_beyond_demand_max_raise_instead_of_returning_zero`。

---

## 3. 尾部外推：给 `max_time` 之外的区间一个明确规则

**原作**：`forest.survival()` 只到 `max_time`，之外没有定义。

**本仓库**：曲线延伸到 `demand_max`，`max_time` 之外按 `survival_tail` 处理：

| 取值 | 做法 | 性质 |
|---|---|---|
| `truncate` | H(t) = 0 | **默认**，论文的截断约定，低估 |
| `geometric` | H(t) = H(m)·r^(t−m)，r 封顶 0.95 | 诊断用，见下 |
| `hold` | H(t) = H(m) | 上界，高估 |

**为什么默认 `truncate`**：观测上限之外的尾部在非参框架里不可识别。
`truncate` 诚实低估；`hold` 拉到 50 格会严重高估（多出几十个 H(m) 项）。

**一个踩过的坑**：最初把 `geometric` 设为默认，结果冒烟时 censoring-aware 的
恢复 MAE 飙到 17.5。原因是删失发生在最高格时该格风险集为 1、hazard = 0，
`r = H(m)/H(m−1)` 恰好等于 1，几何尾部退化成了 `hold`，尾部质量被放大数十倍。
现在 `r` 封顶 0.95，且默认值改回 `truncate`。三种模式的估计量仍满足
`truncate ≤ geometric ≤ hold`，这条不等式写进了测试。

**怎么验**：`tests/test_survival.py::test_fallback_tails_are_finite_and_ordered`，
以及 `RESULTS.md` 里 10 轮冒烟的恢复 MAE（0.67 vs naïve 2.41）。

---

## 4. 评价侧同步改成严格条件

**原作**：`experiment_data.conditional_censored_demand` 用 `cutoff = Y − 2`，
即弱条件 `E[D | D ≥ Y]`。学习侧却用 `H(S)`（严格条件），两边口径不一致。

**本仓库**：新增 `simulation.conditional_censored_demand`，算
`E[D | D > Y] = 1 + E[Z|Z ≥ Y]`，与学习侧同口径；`pipeline.run_round` 用它
计算 `demand_recovery.mae / bias`。

**怎么验**：`tests/test_survival.py` 的解析对照；端到端测试断言
`diag["censoring_aware"]["recovery"]` 存在且有限。

---

## 5. 补上原来缺的单测

原作 `tests/` 只覆盖数据生成器、评价函数和发布完整性——唯一有解析真值的
**生存积分**没有测试。本仓库三个测试文件：

| 文件 | 覆盖 |
|---|---|
| `tests/test_convention.py` | Δ 的定义、同值可辨识性代价、两套口径的差距 |
| `tests/test_survival.py` | 已知 H 的精确还原（3.3922 而非 2.5820）、边界不塌陷、越界抛错、三种尾部的序 |
| `tests/test_end_to_end.py` | 一轮完整流程、三个方法、指标有限、价格落在 [0,1] |

`python tests/test_x.py` 可直接跑，不需要 pytest；装了 pytest 则 `pytest tests/`。

---

## 6. 可复现的运行入口

`run_e0.py` 一次跑完 10 / 100 轮，输出：

```
results/<name>/
  metrics_per_run.csv     每轮 × 每方法的原始指标
  metrics_summary.csv     跨轮均值、标准误、95% CI
  predictions.csv.gz      逐条推荐价格与利润
  diagnostics.json        口径审计、恢复误差、模型诊断
  run_manifest.json       配置哈希、种子、依赖版本
```

种子用 `SeedSequence(master).spawn(rounds)` 派生 `(train_seed, test_seed, fit_seed)` 三元组，
与原文「同一轮共享随机数、各轮独立」的设定一致。

---

## 没有改、但你应该知道的

1. **树的分裂准则**。`ExtraTreesRegressor` 最小化的是观测时间的平方误差，
   不是 ranger 的生存分裂准则。这一版沿用原作实现，没有替换成真正的 RSF——
   换掉会同时改变 C 臂的定义，不适合和这次的口径修正混在一起做。
2. **DGP 的离散性**。`D = 1 + Poisson(λ)` 是离散的，所以同值才会占 10% 量级。
   如果改成连续需求，两套口径的差别会消失，但论文的数值实验就不可比了。
3. **统计功效**。逐轮利润比的标准差在 3–5 pp 量级，100 轮下 C−B 的标准误约
   0.5 pp。要看 0.5 pp 级别的差异，100 轮不够；论文的 3.72 pp 才够。
   `metrics_summary.csv` 里给了 CI，请按区间读，不要只看点估计。
