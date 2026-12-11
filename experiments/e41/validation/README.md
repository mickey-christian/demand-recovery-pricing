# 实际验证记录

原始v4 ZIP副本仅新增experiments/e41；507个原文件逐字节哈希未变。公共fit函数和RSF构造器也没有被全局替换。

- 8项契约测试通过；与E3包同仓库的15项组合测试通过。
- 冻结CSV五场景前五轮输入检查通过；原生成器首轮数据与冻结CSV离散列完全相同。
- pilot.log记录实际五场景×五轮训练，共25场景轮次、300行指标、100次CP拟合，全部收敛与约束通过。
- pilot_check.json：原存档对应轮次回归和公共真实利润重算通过。
- quote_and_cp_regression.json：200000个逐条报价与100次CP拟合系数对上最后一次正式存档。
- reference_statistics_check.json：615项百轮汇总与270项配对差的均值、SE、CI和检验值全部复算对上。
- resume_check.json：25个检查点内容与修改时间不变，新增训练数0。
- prediction_export_check.json和validate_*.log：四方法各50000行报价，通过原E0格式检查。

日志中的SLSQP试探步越界裁剪提示来自原优化器；最终success、目标值和参数域约束均单独检查，没有为了消除提示而调整参数。

百轮资料为已有正式存档，本次不假称重训百轮；四张参考图已检查，见reference/figures。
