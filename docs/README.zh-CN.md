# BOB-Agent V2

**面向机器学习和量化研究的多智能体实验平台。**

模型看到上一轮评分后，能选出更好的策略吗？BOB-Agent V2 用相同的搜索预算比较不同规划方式，保留失败记录，并让复核者从最终决策查到原始证据。

**[在线演示](https://joshpeng600.github.io/BOB-AGENT-V2/)** · [量化归因](https://joshpeng600.github.io/BOB-AGENT-V2/#quant) · [English demo](https://joshpeng600.github.io/BOB-AGENT-V2/#agent/en)

[English](../README.md) · [演示指南](DEMO.md) · [系统架构](ARCHITECTURE.md) · [技术参考](REFERENCE.md) · [实验复现](../tools/FEEDBACK_STUDY.md)

## 直接体验

在仓库根目录运行以下命令，打开终端输出的本地文件地址。只需 Python 3.10 或更高版本，无需安装依赖、下载行情或配置模型密钥。

```bash
python3 tools/research_demo.py
```

演示读取仓库内的历史报告，生成一个可离线打开的中英文 HTML 文件。页面右上角可以核对证据文件和 SHA-256 摘要。

| 视图 | 可交互内容 | 关键发现 |
| --- | --- | --- |
| Agent 评测 | 切换三个半年窗口，比较固定规则、一次性规划、逐步无反馈与逐步有反馈 | [约束解码、提示词与去重改造](../reports/quant_structured_comparison.md)后，完整配对由 0/6 提高到 6/6，同预算下 token 减少 33.9%。[后续消融](../reports/quant_coverage_ablation.md)显示，反馈组平均外层净 Sharpe 低 0.1567。 |
| 量化归因 | 拖动日期查看两条净值曲线，比较动量和岭回归在两种组合控制设置下的表现 | [25 只 ETF 规则策略复算](../reports/quant_evaluator_comparison.md)中，净 Sharpe 从 −1.795 升至 +0.423，最大回撤从 19.61% 降至 6.02%。[2×2 归因](../reports/quant_attribution_2x2.json)将改善分解为信号 48.49%、组合控制 51.51%。 |
| 推荐复核 | 切换两个历史实验，对照 GAUC、nDCG@5 和两条晋级门槛 | [exp_001](../coordination/inbox/E/exp_001_fresh_44fd36_evaluation_result.md) 主分数提升 0.002402，通过门槛。[exp_002](../coordination/inbox/E/exp_002_evaluation_result.md) 增加负样本后下降 0.000611，保留上一版本。 |

## 从 V1 到 V2

[团队 V1](https://github.com/joshpeng600/BOB-AGENT-PUBLIC) 建立了推荐实验的五角色协作流程，留下两次正式验证决策。V2 在此基础上独立开发，将实验执行、模型接入、量化评估和结果复核整合到一个平台中。

![推荐评估与量化评估使用不同的验证流程，共用复核界面](research-flow.svg)

- **Agent 工程。** [编排器](../tools/orchestrator/)支持按角色路由模型、预算限制、人工审批、可恢复执行与哈希校验。[量化规划器](../src/quant/planner.py)执行结构化提案、重复检查与有上限的修复重试。
- **机器学习。** [特征流水线](../src/data/feature_pipeline.py)限制时间窗口，[训练模块](../src/training/)支持 BPR、InfoNCE 和检查点恢复，[复核模块](../tools/experiment_review.py)校验独立评估记录与决策依据。
- **量化研究。** [前视检测](../src/quant/canary.py)扰动未来行情，若历史信号随之变化则拒绝评分。[滚动回测](../src/quant/evaluator.py)跨折延续持仓与净值，按 T+1 执行并计入单边 10 bps 成本。

规则回测与 Agent 选择策略的对照实验分别评估。后者只有三个重复使用的开发窗口，两个种子共享同一段市场行情。官方测试集保持锁定，结果仅供研究复核。

## 本地工作台

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tools/control_tower.py --serve --port 8765
```

打开终端输出的地址。选择「研究演示」查看只读案例，选择「实验复核」展开推荐实验的原始证据。「反馈对照」显示本机最新运行，需先按[复现说明](../tools/FEEDBACK_STUDY.md)生成结果。分享时使用专门的只读演示文件。

[仓库检查与测试](../README.md#run-control-tower-and-tests) · [评估约定](EVALUATION_CONTRACT.md) · [MIT 许可](../LICENSE)
