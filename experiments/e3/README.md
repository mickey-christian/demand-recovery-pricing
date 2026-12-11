# E3 增量模块：总体截断率 × Low–High 不均衡

本目录是交给 E0 整合负责人的代码交付物。将 `experiments/e3/` 放进统一 v4 仓库，即可独立运行 E3 的全部九个场景。无需 E1/E2 结果文件，不读取 PPT 中的数字，不包含 E4 或另一份 E0 实现。

**公共 `pricing_sim/`、`data_loader.py`、`run_scenario.py`、配置、数据生成器、评价函数及根目录依赖文件均不修改。** 所有新增文件仅位于 `experiments/e3/`。

## 1. 唯一基准与依赖

对应用户提供的原始 `E0_分发包_v4(1).zip`，其 SHA-256 为：

```
9052c9f7036da206ad6a38a5a4c2cb74227f94829a03f0d06d121922b867b168
```

解压后的仓库根为 `e0-paper-faithful/`。原包共享代码完整性 digest：

```
21514bedf36c1db8b6be30423602c79f4b2e485082a8aa4253b772283715fbf8
```

`config/paper.yaml` SHA-256：

```
e30291ff21059f2e8c4646168dea82003983981b853556b39e9d9fc60dc419c1
```

详细共享文件哈希见 `reference/base_v4.json`。运行前会核对这些文件，并调用 E0 原有的完整性检查。如果整合负责人已经修改公共代码，检查会指出具体文件；应由负责人审查版本差异，**不能为了通过检查而覆盖公共文件、重建 integrity.json 或删除检查**。

调用的 E0 接口如下，E3 仅负责调度、折外诊断、统计与绘图：

| 公共接口 | 用途 |
|---|---|
| `data_loader.load_train / load_round` | 原包固定种子数据接口 |
| `pricing_sim.scenarios` | 九场景、分组、固定主种子 |
| `pricing_sim.learning.PricingPipeline` | 原有 Naive、RSF + DR 训练与定价 |
| `pricing_sim.learning.OraclePricing` | 同轮共享 Oracle 报价 |
| `pricing_sim.api.check_inputs / check_prices` | 输入字段和价格检查 |
| `pricing_sim.evaluation.evaluate_any / per_run_metrics_any` | 原有真实期望利润和定价评价 |
| `pricing_sim.survival.SurvivalForest` | 原有需求恢复模型 |
| `scripts.recovery_oof._estimate` | 原有折外条件需求诊断 |
| `run_scenario.seed_for` | 原有模型训练种子，不另选种子 |

本包核验环境：Python 3.11.7、NumPy 1.26.4、pandas 2.1.4、SciPy 1.11.4、scikit-learn 1.2.2、PyYAML 6.0.1、Matplotlib 3.8.0、joblib 1.2.0、threadpoolctl 2.2.0。该科学计算环境与已有百轮 E3 存档一致。

原包的 `requirements.lock` 声明了另一套版本，本包没有改它，也不声称已在那套环境复测。完整原锁文件和实测环境均保存在 `reference/base_v4.json`。若需要复现本包的核对结果，可在独立 Python 3.11 环境安装：

```bash
python -m pip install -r experiments/e3/requirements-tested.txt
```

不要用这个模块的依赖文件替换全组根目录的 `requirements.lock`。若使用全组另定的环境，先执行下面的检查与试跑，运行清单会如实记录版本。

## 2. 九个场景与固定设置

每种场景正式重复100轮；每轮训练2000条、测试2000条，Low/High各1000条。九个场景全部由本模块运行，无需先运行 E1 或 E2。

| 总体目标 r | g=0 | g=10个百分点 | g=20个百分点 |
|---|---|---|---|
| 30% | S02：30/30 | S10：20/40 | S11：10/50 |
| 50% | S03：50/50 | S06：40/60 | S07：30/70 |
| 70% | S04：70/70 | S12：60/80 | S13：50/90 |

格内为 Low/High 的目标截断率，分别为 r−g、r+g。组别按 `x1²+x2² ≤ 2/π` 为Low，其余为High。所有场景是泊松市场，`D=1+Poisson(5+x1²+x2²−5P)`。标签沿用 v4：`delta=1(D≤Y)`，刚好卖完为完整观测，截断为 `D>Y`。

读取根目录 `config/paper.yaml`，不提供训练超参覆盖开关。缺货成本0.1、核带宽0.05、DR残差权重0.25、Q网络[100,100]、Q最大迭代180、三折且重复2次、策略重启3次、生存森林500棵树、min_leaf=15、需求积分上界50，主种子20261127，均沿用原包。

每种方法在整个2000条训练记录上拟合，Low/High只在评价阶段分组。不会给两组各训练一个模型。

## 3. 放入总仓库

解压本增量 ZIP，将其中 `experiments/e3/` 放在统一 v4 仓库根目录下：

```
e0-paper-faithful/
  config/paper.yaml
  pricing_sim/
  data_loader.py
  run_scenario.py
  experiments/
    e3/
      run.py
      summarize.py
      plot.py
      check.py
      README.md
      ...
```

所有命令均从 `e0-paper-faithful/` 根目录执行。不需要修改总仓库已有的 `experiments/__init__.py`；本模块也未附带会覆盖它的文件。

## 4. 数据输入：两种方式均不改 E0

**有共享冻结 CSV 时优先使用它。** 默认自动检测 `data/metadata/manifest.json`；也可以通过 `--data` 显式指定根目录。CSV读取适配仅位于本模块 `data.py`，检查清单、生成器及配置哈希、每个实际读取CSV的哈希、样本编号、字段及组别规模。训练只获得七个观测字段，不读取 `ground_truth/`。

```
data/
  metadata/manifest.json
  metadata/scenario_manifest.csv
  train/poisson/S02/train_001.csv ...
  ...
  test/shared/test_001.csv ... test_100.csv
```

冻结批次为 `v4-20261127`；dataset SHA-256：

```
73942521c61b63b27e0c08c3a09ba1e3d41ed4b0bbd8c80f88cc8ee79e4ca8c0
```

**只有原始 v4 ZIP 时也能运行。** 原ZIP的 `data_loader` 按固定种子在内存生成场景，没有扩展冻结CSV。自动模式会明确显示 `data_source=generator`，调用原包 `load_train/load_round`，不重写生成器，不把数据写回公共目录。可显式指定 `--data-source generator`。

显式提供了 `--data` 时必须是有效冻结CSV目录；目录有误会报错，绝不会悄悄改用另一批数据。CSV与generator模式的结果目录签名不同，不能混在同一个断点目录。

## 5. 检查、五轮试跑与正式运行

先检查公共E0和输入，不训练模型：

```bash
python -m experiments.e3.check
python -m unittest experiments.e3.tests -v
```

若共享CSV位于仓库的 `data/`：

```bash
python -m experiments.e3.check --data data --rounds 5
python -m experiments.e3.run --data data --rounds 5 --workers 4 --output results/e3-pilot
python -m experiments.e3.check --results results/e3-pilot --data data --compare-reference
```

只有原始ZIP、没有扩展CSV时：

```bash
python -m experiments.e3.run --data-source generator --rounds 5 --workers 4 --output results/e3-pilot
python -m experiments.e3.check --results results/e3-pilot --compare-reference
```

正式运行，完成九场景各100轮后自动汇总、画图并检查结果：

```bash
python -m experiments.e3.run --rounds 100 --workers 4 --output results/e3
python -m experiments.e3.check --results results/e3 --compare-reference
```

有自定义CSV位置时，给正式命令同样加上 `--data <冻结数据根目录>`。以上只是数据路径、重复轮数和并行数控制；不会改变数据种子、样本量或模型超参。

在macOS或Windows遇到并行环境问题，可用 `--workers 1` 串行运行。代码支持CPU，不需要GPU或联网训练；依赖安装可能需要网络。Matplotlib缓存目录若不可写，可通过环境变量 `MPLCONFIGDIR` 指向可写的临时目录。

## 6. 断点续跑与输出

重跑同一命令会校验已有检查点并只计算缺失部分。也可将同一输出目录的 `--rounds 5` 延长为 `--rounds 100`。数据来源、公共E0、配置、模块代码或运行依赖发生变化时，会拒绝混用结果；请使用另一个输出目录，不要手工篡改清单。损坏的检查点会直接报错，不会被静默当作有效结果。

```
results/e3/
  run_manifest.json         # 基准、配置、输入、模块代码、环境签名
  rounds/S02/001.npz ...    # 逐轮报价、折外绝对误差、指标、耗时及训练警告
  metrics_per_round.csv     # 全部9×100×3方法×3评价组 = 8100行
  metrics_summary.csv      # 均值、SE、95%CI和有效轮数
  paired_differences.csv    # 同轮RSF−Naive差值与CI
  matrix.csv               # 九格、各组、各方法的绘图数据
  group_changes.csv        # S12→S13的分组需求、价格、利润变化
  profit_contributions.csv # S12→S13各组对全市场利润变化的贡献
  data_quality_summary.csv # 实际截断率、零库存及有效恢复数
  summary_manifest.json
  validation.json
  figures/                 # PNG与可编辑SVG
```

`metrics_summary.csv`有459行，`matrix.csv`有81行。矩阵含三个方法；主图筛选 `censoring_aware`，分别展示全市场、Low和High。`reference/metrics_per_round.csv`是独立的百轮数值核对资料，训练入口不会读取它。

若整合负责人需要统一五列报价文件，可从检查点额外导出，无需重训：

```bash
python -m experiments.e3.summarize --output results/e3 --rounds 100 --predictions
```

输出为 `predictions/<方法>.csv.gz`，列为 `scenario_id,round_id,method,sample_id,price`，每方法180万行。默认不导出这些较大的重复报价CSV，逐条报价已保存在检查点中。

## 7. 单独汇总或画图，不重新训练

从当前训练检查点重新汇总：

```bash
python -m experiments.e3.summarize --output results/e3 --rounds 100
python -m experiments.e3.plot --output results/e3
```

利用随包的统一百轮参考记录，检查统计和绘图代码；这个命令**不训练模型**，也不伪装成新实验：

```bash
python -m experiments.e3.summarize --metrics experiments/e3/reference/metrics_per_round.csv --output results/e3-reference
python -m experiments.e3.plot --output results/e3-reference
python -m experiments.e3.check --results results/e3-reference --compare-reference
```

## 8. 评价定义与核对方式

- **需求恢复MAE**：三折留出预测，只比较各方法共同可识别的截断记录；目标为真实条件期望 `E[D|D>Y,X,P]`，不是随机实现需求。真实条件期望仅在模型拟合后的诊断中使用。
- **全市场需求MAE**：按各组有效截断记录数加权，不能简单把Low和High的MAE各取一半。
- **定价与利润**：用同轮共享、独立测试集和原E0真实分布评价函数。不是沿用历史价格下的一次实现利润。每组1000条，定价MAE与平均利润的全市场值等于两组的平均。
- **利润比**：跨轮平均方法利润÷跨轮平均Oracle利润。分组使用本组Oracle作分母，不平均逐轮比值。
- **95%CI**：沿用原E3百轮存档的Student t区间。普通均值按跨轮SE；利润比及其配对差按同轮影响值算SE。它是重复实验均值的区间，不是逐条预测区间。只跑一轮时CI留空，不伪造区间。原公共E0的`evaluate_any`和利润定义没有变化。
- **组贡献**：第四页对应 `r=70%`、`g=10→20`，即S12→S13。每组对全市场利润改善的贡献为 `0.5×(原Regret−新Regret)`，两组之和必须等于全市场利润改善。价格偏差和平均报价也在`group_changes.csv`中保留。

`check --compare-reference`按场景、轮次、组别和方法逐项比较已有百轮参考中的对应轮次；五轮试跑比较前五轮，不拿五轮均值与百轮均值强行比较。参考数据来源、环境和哈希见`reference/manifest.json`，不是PPT四舍五入后的显示数字。默认数值绝对容差1e-8，价格和输入质量另有检查。

整合验收顺序：公共文件哈希通过 → 七项契约测试通过 → 五轮九场景运行完成 → 405行逐轮指标齐全 → 数据/组加权检查通过 → 对应参考轮次核对 → 三张结果图正常生成。验证实录见`validation/`。

## 9. 文件范围与交接边界

本包只新增 `experiments/e3/`，不要求整合agent重写公共算法、拷贝另一份数据生成器、修改根目录配置或替换E0文件。数据和大规模训练检查点由总仓库负责人统一管理；本包附上小体积数值参考和实际接入验证记录，不重复打包全部训练数据。

整合代码时只复制本目录，按上面的命令验证。遇到公共版本差异，保留报错并审查，不通过调整种子、超参或硬编码图中数字来消除差异。
