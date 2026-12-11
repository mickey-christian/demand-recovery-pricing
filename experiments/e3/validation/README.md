# 本包实际验证记录

本次交接检查在用户提供的原始v4 ZIP解压副本中完成，仅新增experiments/e3。公共原始文件507个逐字节哈希不变。

- contract_tests.log：7项契约测试通过。
- input_check.json：九场景前五轮输入，行数、七观测字段、每组1000条和冻结文件哈希通过。
- generator_csv_comparison.json：首轮九训练表和共享测试表，原始生成器与冻结CSV的离散列完全相同；浮点差不超过1e-12。
- pilot.log / pilot_run_manifest.json：实际调用原E0训练，九场景各五轮，共45次场景轮次，并非用参考结果冒充训练。
- pilot_metrics_per_round.csv：实际405行逐轮结果。
- pilot_check.json：45个检查点、同轮共享Oracle、组别加权、公共真实利润重算和405行参考回归核对。
- reference_statistics_check.json：独立归档的459个百轮均值、SE和区间全部对上；百轮数据用于核对与作图，本次没有重新训练百轮。
- resume_check.json：原命令再次运行，45个检查点哈希和修改时间不变，新增训练数0。
- prediction_export_check.json及validate_*.log：三种方法各90000行标准报价，通过原E0提交格式检查。
- handoff_validation.json：完整交接验收摘要。

五轮只用于验证接入和运行流程，不能代替正式百轮实验。三张百轮参考图已人工检查，见reference/figures。
