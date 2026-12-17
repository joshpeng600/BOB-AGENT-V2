# 量化评估器复算对照

固定同一份 25 ETF 日线数据、规则研究计划、策略参数、3 个验证折和单边 10 bps 交易成本。验证期为 2023-01-03 至 2024-06-28，开发数据截止日为 2024-06-30。本次仅运行规则策略与四组归因，LLM 调用次数为 0。

- 数据 SHA-256 为 `6856160fe0862736d6da8b526e6dfe42b5c745e541188b6faf403ebd25afd27c`。
- 旧评估器 SHA-256 为 `a36ed221fab1e77f27654b318a2345628149f93cb7baaf9c9a8acb0003e15c25`。历史输入报告见 [规则策略](https://github.com/joshpeng600/BOB-AGENT-V2/blob/9e120d1d3a5c23c3a892671ce2c13b4bde2cad84/reports/quant_campaign_summary.json) 和 [2×2 归因](https://github.com/joshpeng600/BOB-AGENT-V2/blob/9e120d1d3a5c23c3a892671ce2c13b4bde2cad84/reports/quant_attribution_2x2.json)。
- 新评估器 SHA-256 为 `b3b9a4edaab4ca8823dd4fbdbc91b0a513029552ec573e1159456ce27c179bae`，复算代码提交为 `7e557971ebea485f6e25985bd760a685edc9d97f`。完整输出见 [规则策略](quant_campaign_summary.json)、[2×2 归因](quant_attribution_2x2.json) 和 [逐轮决策](../coordination/quant_history.jsonl)。

## 规则策略

| 实验 | 策略 | 旧净 Sharpe | 新净 Sharpe | 新减旧 | 两版决策 |
|---|---|---:|---:|---:|---|
| qexp_000 | baseline_mom_20d | -2.094926 | -1.794542 | +0.300384 | BASELINE |
| qexp_001 | short_term_reversal_5d | -2.640342 | -2.538019 | +0.102323 | REJECT |
| qexp_002 | jegadeesh_titman_12m_skip1m | -1.176828 | -1.372266 | -0.195438 | KEEP |
| qexp_003 | canary_negative_control_leaky | — | — | — | REJECT_LOOKAHEAD |
| qexp_004 | vol_scaled_120d_trend | -2.024980 | -2.050470 | -0.025490 | REJECT |
| qexp_005 | walk_forward_ridge_multifactor | +0.133336 | -0.018551 | -0.151887 | KEEP |
| qexp_006 | turnover_buffered_12m_skip1m | -0.923986 | -1.021590 | -0.097604 | REJECT |
| qexp_007 | inv_vol_crash_protected_ridge | +0.605870 | +0.423411 | -0.182459 | KEEP |

两版均保留 qexp_007。qexp_003 为前视偏差对照，均在评分前被拦截。连续净值曲线从 371 个日收益点增至 373 个。新版计入两段跨折收益，延续持仓并按实际调仓付费；全期 Sharpe 用连续日收益计算。该对照反映这些修复的合计影响。

| qexp_007 指标 | 旧 | 新 |
|---|---:|---:|
| 相对基线的净 Sharpe 增益 | 2.700796 | 2.217953 |
| 最大回撤 | 6.02% | 6.02% |
| 平均日换手 | 9.86% | 9.47% |
| 累计收益 | 3.60% | 2.97% |
| RankIC | 0.028152 | 0.026153 |
| DSR | 0.221691 | 0.192222 |

## 信号与组合控制的 2×2 归因

S0 为 20 日动量，S1 为四因子 Ridge。P0 为等权原始信号，P1 联合使用逆波动率加权、EMA 平滑和调仓缓冲。

| 组合 | 旧净 Sharpe | 新净 Sharpe | 新减旧 |
|---|---:|---:|---:|
| S0_P0 | -2.094926 | -1.794542 | +0.300384 |
| S0_P1 | -0.935003 | -0.987972 | -0.052969 |
| S1_P0 | -0.864339 | -1.055028 | -0.190689 |
| S1_P1 | +0.605870 | +0.423411 | -0.182459 |

| 净 Sharpe 分解 | 旧 | 新 |
|---|---:|---:|
| 总改善 | 2.700796 | 2.217953 |
| 信号贡献 | 1.385730 | 1.075448 |
| 组合控制贡献 | 1.315066 | 1.142505 |
| 信号占比（%） | 51.310000 | 48.490000 |
| 组合控制占比（%） | 48.690000 | 51.510000 |
| 交互项 | 0.310286 | 0.671869 |

交互项已平分到两项 Shapley 贡献中。新口径下组合控制的份额略高于信号。这个比较只描述当前资产池、参数和验证期。

## 复现

在上述代码提交的干净检出中，使用与上述哈希一致的本地行情目录执行。两条命令会写入该检出的报告目录。

```sh
python tools/quant_research_loop.py --planner rule --data-dir data/quant
python tools/quant_attribution_study.py --data-dir data/quant
```
