# E0 baseline · 论文原口径版

> **现在的状态（2026-11-28，v3）**
>
> **E0 基准（c=0.1，论文设定，100 轮）**：naïve **98.873%**、aware **99.080%**、
> **C − B = +0.207 pp**（95% CI [+0.162, +0.253]），两臂逐轮相关 +0.837。
>
> **主指标是需求恢复误差，不是利润比。** 利润效应在 c=0.1 下只有 0.2 pp，
> 低于噪声；恢复误差的效应是 3.4 倍（2.4 → 0.7）。
>
> **为什么不用更大的 c**：试过 c=0.3 / 1.0 / 2.0，利润效应确实变大（0.2 → 2.3 → 5.5 pp），
> 但截断率高时方法会塌到边界价（c=2.0 时 50% 截断的场景利润变负）。
> 根因是 Q̂ 在截断严重时的估计偏差，不是优化器。详见 REVISED_PLAN。
>
> - 分发：[dist/E0_分发包_v3.zip](../dist/E0_分发包_v3.zip)（45 MB，含冻结数据）
> - **v3 修了 Q 折外预测的 bug**（v2 是样本内预测），E0 已用修正版重跑
> - **E1 已跑完**：C − B 从 +0.21 pp（10%）单调降到 −0.77 pp（90%），40–50% 之间过零。
>   详见 [results/E1/REPORT.md](results/E1/REPORT.md)
> - 组员必读：[docs/实验手册.md](docs/实验手册.md) 与 [docs/协作契约.md](docs/协作契约.md)
> - 为什么这么定：[investigation/REVISED_PLAN.md](investigation/REVISED_PLAN.md)
> - 调查全过程：[investigation/FINDINGS.md](investigation/FINDINGS.md)

`Offline Feature-Based Pricing Under Censored Demand`（Tang, Qi, Fang & Shi, *M&SOM* 2025）
的 E0 复现基线，**保留论文 Lemma 4 的原始公式**，把周围的口径与边界处理补齐。

> 一句话：公式没动，改的是让它成立的那一半——截断指示符的定义、积分上界、以及评价侧的条件事件。

---

## 为什么会有这个仓库

原 baseline 用 `Δ = 1(S < Y)`（论文 §2.2），却配了论文 §3.1.2 / Lemma 4 的
`S + ∫ H(t)/H(S) dt`。这两者不是同一个条件事件：

| 公式 | 它实际算的 | 配套的 Δ |
|---|---|---|
| `S + Σ H(t)/H(S)` | `E[D \| D > Y]` | `Δ = 1(D ≤ Y)` |
| `S + Σ H(t)/H(S−1)` | `E[D \| D ≥ Y]` | `Δ = 1(D < Y)` |

原 baseline 把左列公式和右列数据拼在一起。本仓库的做法是**把数据搬到公式那一侧**，
让 `H(S)` 原样成立——代价是同值记录要靠真实需求 D 才能判定，这个代价被显式测量出来
（见 `pricing_sim/diagnostics.py` 与 `FIXES.md` 第 1 条）。

另一条独立的修正是积分上界：原来用「训练集最大销量」，导致测试记录 `S ≥ max` 时
静默返回「没有未满足需求」，并让恢复值在支撑边界塌掉一个单位。现在用配置常量
`demand_max`。

---

## 快速开始

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt          # Windows: .venv\Scripts\pip

python run_e0.py --rounds 5   --output results/smoke     # 约 2 分钟
python run_e0.py --rounds 100 --output results/e0-100    # 正式对照
```

跑测试：

```bash
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/pytest tests/ -q
# 或者不装 pytest，直接跑：
python tests/test_convention.py && python tests/test_survival.py && python tests/test_end_to_end.py
```

输出目录：

```
results/<name>/
  metrics_per_run.csv     每轮 × 每方法的原始指标
  metrics_summary.csv     跨轮均值、标准误、95% CI
  predictions.csv.gz      逐条推荐价格与利润
  diagnostics.json        口径审计、需求恢复误差、模型诊断
  run_manifest.json       配置哈希、种子、依赖版本
```

---


## 分发包（含数据）

**代码在 git 里，数据不在**（32 MB，被 .gitignore 排除）。完整的 E0 分发包：

```
dist/E0_分发包_v1.zip     45 MB
  00_先读我.txt            组员从这里开始
  e0-paper-faithful/
    data/e0/               冻结的 100 轮数据（403 个文件，带 SHA256）
    results/e0-paper-c2/   官方基准：指标 + 逐条预测
    config/paper.yaml      唯一配置
    docs/实验手册.md        组员必读
    pricing_sim/ tests/ scripts/
```

已做过「解压到空目录 → 跑口径自查 → 跑测试」的验证。

## 结果（100 轮）

> **先读 [investigation/FINDINGS.md](investigation/FINDINGS.md)。**
> 它推翻了下面的结论：+0.62 pp 是**实现噪声**，不是截断修正的价值。
> 修好 DR 项与 Q 的跨折平均后，两种方法都到 99.0% / 99.2%，差距 0.14 pp；
> 而按定义解析计算，这个价值在 c = 0.1 下只有 **0.02 pp**。

[RESULTS.md](RESULTS.md) 是当前实现的正式对照（保留作基线记录）：

- 利润比：naïve **95.96%**、censoring-aware **96.57%**，**C − B = +0.62 pp**
- 配对检验：95% CI **[−0.20, +1.44]**，t(99)=1.50，**不显著**
- 论文报告 +3.72 pp

三条要点：

1. **口径修正没有解决问题**：论文口径版 0.618 vs 原 baseline 0.637，差 0.02 pp。
   P0-1 / P0-2 是真 bug，但不是缺口的原因。
2. **缺口仍全在 naïve 臂**：aware 只比论文高 0.39 pp，naïve 高 3.50 pp。方法复现了，反例没复现。
3. **瓶颈在定价不在恢复**：需求恢复误差降了 70.8%，价格误差只降 9.6%，利润只涨 0.6 pp。

`results/smoke-10/` 保留了 10 轮冒烟记录（用于流水线自检，不能当结论）。

---

## 目录

```
config/baseline.yaml          全部参数（含 demand_max、survival_tail）
pricing_sim/
  simulation.py               DGP（Δ = 1(D ≤ Y)）、期望利润、真实条件需求
  survival.py                 生存森林 + 代理利润（论文公式）
  learning.py                 f̂、Q̂、策略网络、DR 估计
  evaluation.py               Oracle、利润比、Regret
  diagnostics.py              口径审计（同值被偷看了多少条）
  pipeline.py                 单轮编排
tests/                        三个测试文件
run_e0.py                     命令行入口
FIXES.md                      逐条改动与验证
```

---

## 关键参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `algorithm.survival_mode` | `paper` | 只接受论文 §3.1.2 口径 |
| `algorithm.demand_max` | 50 | 积分上界 `D_max`（论文 Assumption 3(b)） |
| `algorithm.survival_tail` | `truncate` | 论文的截断约定；另有 `geometric` / `hold` 作诊断 |
| `simulation.inventory_mean` | 6.0 | `Y = ⌊N(6, 2)⌋`，2 是方差 |

`demand_max` 必须大于训练集最大销量，否则 `fit` 直接报错；测试记录若 `S ≥ demand_max`，
`surrogate_reward` 抛错而不是返回 0。

---

## 已知偏差与限制

1. **同值需要偷看 D。** 这是保留论文口径的直接代价：`S = Y` 的 10% 量级记录被标为
   「需求已观测」。`diagnostics.json` 的 `convention.n_ties_revealed` 会报出条数。
   如果你想避免这一点，就得改用 `H(S−1)` 并把 Δ 留在 §2.2——那是另一条自洽的路。
2. **树的分裂准则不是 RSF。** `ExtraTreesRegressor` 最小化观测时间的平方误差，
   ranger 用的是生存分裂准则。沿用原作实现，未替换。
3. **尾部外推是假设。** 默认 `truncate`（观测上限之外按 0）是论文的约定，方向是低估；
   `hold` 与 `geometric` 只作诊断，后者在「最高格删失」时会因 r → 1 而失真，
   已封顶 0.95。三者的序 `truncate ≤ geometric ≤ hold` 有测试守着。
4. **统计功效有限。** 逐轮利润比标准差 3–5 pp，100 轮下 C−B 的标准误约 0.5 pp。
   请读 `metrics_summary.csv` 的置信区间，不要只看点估计。

---

## 推送到 GitHub

仓库已在本地初始化（`git log` 可见一条提交），但**没有远端**——生成这份仓库的机器上
没有任何 GitHub 凭据，所以建库与推送需要你来做。

**方式一：网页建空仓库，再挂 remote**

```bash
git remote add origin https://github.com/<你的用户名>/e0-paper-faithful.git
git push -u origin main
```

**方式二：用仓库里的脚本（推荐）**

先在 <https://github.com/new> 建一个空仓库 `e0-paper-faithful`，**不要**勾选
README / .gitignore / license，然后：

```powershell
.\scripts\push_to_github.cmd -Repo e0-paper-faithful -User <你的GitHub用户名>
```

脚本会自动找 git（含 MinGit 免安装路径）、检查提交、挂 remote 并推送，最后打印
可分享的链接。用 `.cmd` 而不是 `.ps1`，是因为本机 PowerShell 的执行策略禁止直接运行脚本。

推送成功后，分享给组员的形式：

| 用途 | 链接 |
|---|---|
| 仓库首页 | `https://github.com/<user>/e0-paper-faithful` |
| 目录树（最常用） | `https://github.com/<user>/e0-paper-faithful/tree/main` |
| 一键下载 zip | `https://github.com/<user>/e0-paper-faithful/archive/refs/heads/main.zip` |

私有仓库需要在 Settings → Collaborators 里逐个邀请组员的 GitHub 账号。

**提交作者目前是占位身份**，改成你自己的再推：

```bash
git config user.name  "你的名字"
git config user.email "你的GitHub邮箱"
git commit --amend --reset-author --no-edit
```

> 本机若还没有 git：`scripts/` 里的脚本会提示。Windows 上最省事的是
> [Git for Windows](https://git-scm.com/download/win)；不想装也可以下
> [MinGit](https://github.com/git-for-windows/git/releases)（免安装 zip），
> 解压后把 `cmd` 目录加进 PATH 即可。

---

## 出处

代码结构与 `pricing_sim/` 的 `learning.py` / `evaluation.py` 来自原作者实现
（`RoxyisOrange/offline-pricing-baseline`），本仓库只改口径、上界、尾部与测试，
改动逐条记在 [FIXES.md](FIXES.md)。
