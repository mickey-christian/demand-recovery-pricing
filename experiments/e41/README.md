# E4.1 增量模块：CP 与 RSF 的需求恢复和定价比较

本包整理最后一次完成的 E4.1 版本。只新增 `experiments/e41/`，放入原始 v4 E0 仓库即可运行五个泊松场景。不依赖 E3 增量包、不读取其他组员结果目录，不包含跨市场实验的运行代码。

**公共 E0 文件、配置、随机种子和训练超参数均不修改。** 本目录与 `experiments/e3/` 路径不重叠，两个增量包可以同时放进总仓库。

## 1. 先接入并运行

把 ZIP 中的 `experiments/e41/` 复制到 `e0-paper-faithful/` 根目录。保留根目录原有文件；无需创建或覆盖公共 `experiments/__init__.py`。

```text
e0-paper-faithful/
  config/paper.yaml
  pricing_sim/
  data_loader.py
  run_scenario.py
  experiments/
    e41/
      adapter.py
      demand.py
      run.py
      summarize.py
      plot.py
      check.py
      README.md
      ...
```

从仓库根目录执行：

```bash
# 检查原始v4及输入，不训练模型
python -m experiments.e41.check
python -m unittest experiments.e41.tests -v

# 五个场景各五轮接入试跑
python -m experiments.e41.run --rounds 5 --workers 5 --output results/e41-pilot
python -m experiments.e41.check --results results/e41-pilot --compare-reference

# 正式五场景、每场景100轮；自动汇总、画图和检查
python -m experiments.e41.run --rounds 100 --workers 5 --output results/e41
python -m experiments.e41.check --results results/e41 --compare-reference
```

有冻结CSV时自动读取仓库的 `data/metadata/manifest.json`。自定义位置加上 `--data <冻结CSV根目录>`；显式路径无效时直接报错，不偷偷更换数据。只有原始 v4 ZIP、没有扩展CSV时，自动调用原包固定种子 `data_loader` 在内存生成数据，也可指定 `--data-source generator`。不会写入公共数据目录。

与上一版E3一样，支持CPU运行、离线训练和断点续跑。内存有限时减少 `--workers`，也可以用1串行运行。依赖安装可能需要网络，训练过程不需要网络。

## 2. 对应的 E0 与环境

对应用户提供的原始 `E0_分发包_v4(1).zip`，SHA-256：

```text
9052c9f7036da206ad6a38a5a4c2cb74227f94829a03f0d06d121922b867b168
```

原包共享完整性digest：

```text
21514bedf36c1db8b6be30423602c79f4b2e485082a8aa4253b772283715fbf8
```

配置 `config/paper.yaml` SHA-256：

```text
e30291ff21059f2e8c4646168dea82003983981b853556b39e9d9fc60dc419c1
```

`reference/base_v4.json`列出共享文件哈希、原包锁文件与实际验证环境。入口先比较共享文件，再执行E0本身的完整性检查。遇到版本差异，整合负责人应审查具体文件，不要覆盖公共E0、删除检查或重新生成完整性清单来强行通过。

核验环境与上次正式存档一致：Python 3.11.7、NumPy 1.26.4、pandas 2.1.4、SciPy 1.11.4、scikit-learn 1.2.2、PyYAML 6.0.1、Matplotlib 3.8.0、joblib 1.2.0、threadpoolctl 2.2.0。需要独立复现环境时：

```bash
python -m pip install -r experiments/e41/requirements-tested.txt
```

不替换全组根目录 `requirements.lock`。原锁文件声明了另一套环境，本次没有声称在那套环境复测；完整原文保存在基准清单中。若使用另一套全组统一环境，先执行试跑和数值核对，版本会记录到每次运行清单。

## 3. 五个场景与冻结设置

| 场景 | Low / High目标截断率 | 总体目标 | 不均衡幅度g |
|---|---|---|---|
| S01 | 10% / 10% | 10% | 0个百分点 |
| S03 | 50% / 50% | 50% | 0个百分点 |
| S05 | 90% / 90% | 90% | 0个百分点 |
| S07 | 30% / 70% | 50% | 20个百分点 |
| S09 | 10% / 90% | 50% | 40个百分点 |

每场景100轮，每轮训练2000条、测试2000条，Low/High各1000条。每种方法在全体2000条上拟合，分组只用于评价。同轮所有场景和方法共用一份独立测试集与Oracle价格。

需求机制为 `D=1+Poisson(5+x1²+x2²−5P)`。`delta=1(D≤Y)`，刚好卖完为完整观测，截断为 `D>Y`。固定配置沿用v4：缺货成本0.1、核带宽0.05、DR残差权重0.25、Q网络[100,100]、最大迭代180、三折且Q重复2次、策略重启3次、RSF近似500棵树、min_leaf=15、积分上界50、主种子20261127。代码不提供调参或另选训练种子的开关。

冻结CSV版本为 `v4-20261127`，dataset SHA-256：

```text
73942521c61b63b27e0c08c3a09ba1e3d41ed4b0bbd8c80f88cc8ee79e4ca8c0
```

输入目录为 `data/train/poisson/<场景>/train_001.csv` 至 `train_100.csv`，测试为 `data/test/shared/test_001.csv` 至 `test_100.csv`，清单位于 `data/metadata/`。只读七个训练观测字段；真值、真实系数和Oracle均不进入训练。

## 4. 这是不是上次跑的 CP 和 DR？

是同一个需求估计器和相同下游算法：

- `demand.py`的`CensoredPoissonDemand`类直接取自最后一次正式运行。类的AST哈希在`reference/last_run_code.json`中核对，不改似然、初始化或优化器。
- 模型为 `lambda=theta0+theta1*x1²+theta2*x2²+theta3*P`，`D=1+Poisson(lambda)`。
- 完整观测似然为 `logpmf(S−1)`，截断观测为 `logsf(Y−1)`，与 `D>Y` 一致。
- 初始化 `[2,0.5,0.5,-2]`，参数边界 `[(0.5,20),(-5,5),(-5,5),(-20,-0.05)]`，SLSQP、解析梯度、maxiter=400。八个特征域角点约束 `lambda≥0`。完整拟合与三折拟合均检查收敛。
- 原包中另一个直接按拟合分布求最优价的CP类，不是本次方法；本次CP需求恢复后，仍走公共Q/DR定价。

**接入口为何在本模块？** 上次运行在公共`PricingPipeline.fit`增加了`demand_model`参数。原始v4并没有这个参数，而本次交付要求不修改公共E0，所以`adapter.py`在调用原fit时使用一份私有名字空间，只把本调用中的需求模型构造器换成CP。它执行原fit的同一段字节码，不复制/重写DR算法，不覆盖共享函数，也不修改公共模块全局变量。

适配器每次检查原函数和公共RSF构造器仍未改变。单元测试检查名字空间隔离，实际五轮试跑再按原存档核对需求误差、报价/利润指标和CP拟合结果。不能将这个适配器随意套到另一版E0；基准哈希不符应先审查。

对总仓库的方法注册入口是：

```text
experiments.e41.adapter:CensoredPoissonDR
```

需要完整E4.1的五场景、折外恢复、区间与绘图时，用本目录的`run`入口；仅注册一个类不能替代完整实验调度。

## 5. 与上次存档的运行组织区别

上次E4.1复用了已存在的Naive/RSF报价。本模块为了可独立交接，重新调用同一个公共E0训练Naive/RSF，再训练CP；不需要任何旧结果目录。共同的密度拟合结果按相同数据和种子复用，不改变预测定义。

因此本次新运行能记录Naive/RSF的完整拟合耗时和Q诊断，而上次泊松基线存档缺少这些字段。它们是新运行的实测诊断，不能反填成“上次就记录了”。主要需求、定价、利润和覆盖率应与上次对应轮次一致；耗时受机器、并行任务和缓存影响，不做逐值回归，也不能据模块拟合耗时宣称整套流程按同一倍数加速。

## 6. 输出与统计口径

```text
results/e41/
  run_manifest.json
  rounds/<场景>/<轮次>.npz   # 四方法报价、三方法有符号折外误差、指标、CP诊断
  metrics_per_round.csv     # 5×100×4方法×3评价组 = 6000行
  metrics_summary.csv       # 均值、SE、95%CI、有效轮数
  paired_differences.csv    # CP−RSF、CP−Naive、RSF−Naive配对差值与区间
  plot_data.csv             # 全市场核心画图数据
  cp_fit_diagnostics.csv    # 全量和三折CP拟合，正式共2000次
  data_quality_summary.csv
  summary_manifest.json
  validation.json
  figures/                  # 四张对照图，PNG与SVG
```

- **需求恢复主指标**：三折留出预测，在同场景、同轮三方法都可识别的相同截断记录上评价 `E[D|D>Y,X,P]`。整体按共同截断记录数加权，不是两组误差直接平均。
- `demand_mae_available`另报各方法自身可识别人群的误差，评价人群可能不同；不能代替主指标。
- **利润**：调用原E0公共真实期望利润评价，不沿用历史价格下的一次实现销量。Oracle、推荐价格和真实分布按同轮测试记录对齐。
- **利润比**：跨轮平均利润÷跨轮平均Oracle利润。组别用各自的Oracle分母。差值为前方法减后方法，利润比差直接用百分点表示。
- **95%区间**：沿用最后E4.1汇总的 `estimate±1.96×SE`；比值差采用同轮影响值SE。和E3原存档使用t区间的口径分别标明，不悄悄替换。区间未做多重比较校正。一轮诊断时无法估计的区间留空。
- **耗时图**：`oof_recovery_fit_seconds/3`，再跨轮汇总。只含约1333条训练记录上的需求模型fit，不含预测和后续定价。
- **CP系数**：诊断中保留每轮系数和收敛信息，未计算单次MLE的参数协方差或参数置信区间。

## 7. 断点续跑、单独汇总和报价导出

重复同一运行命令，校验已有检查点并跳过已完成任务。可以把同目录的5轮延长到100轮。数据来源、公共E0、配置、模块代码或运行环境变化时，拒绝混用目录；损坏检查点会报错。

```bash
# 不重训，从当前检查点重新汇总、画图
python -m experiments.e41.summarize --output results/e41 --rounds 100
python -m experiments.e41.plot --output results/e41

# 额外导出公共五列报价CSV，每方法正式100万行
python -m experiments.e41.summarize --output results/e41 --rounds 100 --predictions
```

报价列为 `scenario_id,round_id,method,sample_id,price`，文件位于 `predictions/<方法>.csv.gz`。可以调用原E0的`validate_submission.py`检查。

## 8. 参考结果与接入验收

`reference/`只包含最后一次E4.1泊松部分：6000行逐轮指标、615项原汇总、270项配对差、500次完整CP拟合、来源哈希与实际依赖。训练入口不会读取这些结果表。没有新增研究场景，也不会把参考表当作模型输出。

不用训练即可复算原百轮统计和图表：

```bash
python -m experiments.e41.summarize --metrics experiments/e41/reference/metrics_per_round.csv --output results/e41-reference
python -m experiments.e41.plot --output results/e41-reference
python -m experiments.e41.check --results results/e41-reference --compare-reference
```

`check --compare-reference`按场景、轮次、组别、方法核对对应原存档；五轮对前五轮，不拿五轮均值与百轮均值比较。数值容差1e-8，不比较机器相关耗时和过去缺失的Q诊断。原始完整CP系数也保留，供验证优化器与数据版本。

本包的验收为：原v4公共文件哈希不变 → 8项契约测试 → 五场景各五轮实际训练 → 300行逐轮指标/100次CP拟合通过 → 原存档回归与公共评价重算通过 → 断点续跑不重训 → 公共提交格式通过 → 图表正常生成。记录见`validation/`。

本次交付只做五轮接入验证，不假称重新训练了百轮；随包百轮资料是最后一次正式运行的原存档。本目录只做E4.1的运行与复现，报告另交。
