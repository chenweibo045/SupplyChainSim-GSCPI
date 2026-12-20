# SupplyChainSim-GSCPI v2（可执行参考实现）

本目录是对原仓库 `chenweibo045/SupplyChainSim-GSCPI` 的**重构版参考实现**，
重点解决三件事：智能体规范可执行化、结算口径正确化、回测口径诚实化。

## 快速开始

```bash
python -m venv .venv && .venv/bin/pip install numpy pandas matplotlib
.venv/bin/python -m scsim.demo --selftest    # 自测
.venv/bin/python -m scsim.demo               # 情景 demo 全流程 + 出图（results/）
.venv/bin/python -m scsim.benchmark          # 真实数据基准：面板 + train/test + baselines + ours
```

只需 `numpy / pandas / matplotlib`，不依赖 sklearn、statsmodels、LLM API。

## 目录

| 文件 | 作用 |
|---|---|
| `scsim/profiles.py` | 13 个智能体的 Profile（禀赋/暴露/行为参数），字段带单位与来源 |
| `scsim/actions.py` | 动作空间：12 个动作 × 强度档位 0–3，含前置条件与效应表 |
| `scsim/dynamics.py` | 状态更新算子：perceive → belief → decide → transition + 黑板传导 |
| `scsim/settle.py` | 状态 → 27 个 GSCPI 子指标 → σ 归一 → ΔGSCPI（分通道） |
| `scsim/aggregate.py` | 官方三步管道复现（单方程 OLS 需求剥离 → PCA/EM → 标准化） |
| `scsim/backtest.py` | 诚实回测：修正 look-ahead 与方向指标；事件窗口；留一校准 |
| `scsim/events.py` | 12 个历史冲击的结构化编码（与在线 LLM 输出同格式） |
| `scsim/build_dataset.py` | 从原始抓取数据构建月度代理面板 `data/panel_monthly.csv` |
| `scsim/ours.py` | **ours**：多智能体仿真 + 数据同化（nudging）的月度 h=1 预测器 |
| `scsim/benchmark.py` | 端到端基准：train/test 协议、baselines、ridge、ours、DM 检验 |
| `scsim/demo.py` | 端到端演示与报告生成 |
| `scsim/viz.py` | 论文用图 |

## 真实数据基准（`python -m scsim.benchmark`）

**数据集与切分**：目标变量为官方 GSCPI（346 期，1998-01 ~ 2026-10）；
代理面板由 `build_dataset.py` 从开放数据源构建——运输通道 BDI/BCTI/BDTI
（波罗的海系列，日频月均→对数月差分）+ Drewry WCI（Harpex 的开放替代）；
PMI 通道用 OECD BTS 的订单簿（OB→积压代理）与产成品库存（FG→库存代理），
覆盖 USA/EA20/DEU/KOR/GBR（CHN/JPN/TWN 无公开序列）。
**train = 1998-01 ~ 2019-12，test = 2020-01 ~ 2026-10**（测试期覆盖疫情、苏伊士、
俄乌、上海封控、红海、关税升级全部重大事件）。z 分只用训练期 σ；ours 增益与
事件增益只在训练期拟合——无泄漏。

**h=1 测试期结果**（n=82，最新一次运行，见 `results/benchmark_test.csv`）：

| 模型 | RMSE | MASE | dir_big |
|---|---|---|---|
| **ours_mas_da**（仿真+同化） | **0.5127** | 1.0007 | 0.561 |
| naive | 0.5174 | 1.000 | — |
| ar1_diff | 0.5207 | 1.003 | 0.537 |
| ours_event（事件机制） | 0.5246 | 1.012 | 0.146 |
| ridge（z_F, z_P, Δg₋₁） | 0.5334 | 1.020 | 0.464 |
| drift3 | 0.6043 | 1.169 | 0.585 |

DM：ours vs naive = −0.97（不显著），vs ridge = −2.18（5% 显著）。
结论保持诚实口径：**ours 在 RMSE 上最优，与 naive 的差异尚不显著**；
GSCPI 接近随机游走，单月点预测空间本就有限——系统价值在情景推演、
事件归因与实时监测，不在点预测碾压基线。

### ours 方法（`scsim/ours.py`）

信息集 = t-1 月末已发布代理序列（与 backtest h=1 同口径）。每月一步：

1. **同化**：观测 z_F 把承运人即期运价往观测方向拉（nudging，
   `spot += λ·(100·(1+ν·z_F) − spot)`）；z_F+z_P 合成结构化
   Shock `s = clip(κ·relu(z_F+z_P), 0, 1)`（与在线 LLM 新闻解析同一代码路径）；
2. **传播**：`Simulation.step`——感知→信念→决策→转移 + 黑板传导（机制核心）；
3. **结算**：ΔĜ = gain_freight·F + gain_pmi·P，增益训练期网格拟合、测试期冻结。
   负向月份 s=0，状态自然衰减 → 自动产出负 ΔĜ（压力缓解）。

训练期拟合同化增益（原始单位增益部分和口径）：
gain_freight = 0.000，gain_pmi = 8.956（标准化网格增益见 `results/benchmark_summary.json`）。

## 与原仓库的关键差异

1. **单位修正**：原 demo 把"百分比变化 / 100"当作 z 分增量，导致红海情景 ΔGSCPI≈+3.7
   （历史单月最大仅 +1.40）。v2 用 `Δz = Δx / σ_x` 并引入分通道增益标定。
2. **回测修正**：`drift3` 原实现含未来信息（`g.diff().rolling(3)`），修正后 RMSE 从
   0.314 升至 0.444，**不再优于** naive（0.377）；方向准确率原口径错位一期。
3. **状态更新重构**：运价由"每月乘 1.22"改为"压力池 + 部分调整"，避免指数爆炸；
   指标是有记忆的状态量，不是当期动作的函数。
4. **归因**：载荷冻结时 GSCPI 对 z 线性，指标级归因**精确可加**；智能体级用反事实边际贡献。

## 已发现的实证结论（详见文档 §8）

- GSCPI 近似随机游走，带均值回复的朴素基准（`0.9·G_{t-1}`）最强：RMSE 0.371。
- 12 个历史冲击的留一检验：机制冲量与后续实际变动 **r = −0.31**，0/12 跑赢"不变"基准。
- 红海（2023-12）是反例：模型预测压力上升，实际 GSCPI 连续三个月下跌。
- 机制模型的"隐含增益"为 0.83（按波动率对齐），说明其灵敏度设定偏高约 2.8 倍。

> 这些结果不否定系统价值，但否定了"以点预测精度超越基线"的主张。
> 建议把项目定位为**结构化重构 + 情景归因 + 实时监测**。

## 本地交互看板（零 Web 依赖）

无需安装 Streamlit / Flask，仅依赖 Python 标准库 + 项目已有依赖：

```bash
python3 server.py          # 默认 http://localhost:7100
# 或指定端口
python3 server.py --port 8080
# 若本地有 Node/npm，也可 npm run dev（等价于 python3 server.py）
```

浏览器打开 `http://localhost:7100` 包含两个页面：
1. **多智能体情景仿真**：红海、苏伊士堵船、疫情、巴拿马干旱、美西拥堵预设或自定义冲击参数，实时运行 13 智能体博弈并输出逐月 ΔGSCPI、反事实边际归因、首月 Top 指标响应与动作分布。
2. **真实数据基准**：展示测试期（2020-01 ~ 2026-10）官方真值与 Ours/Naive 预测曲线、完整基线 RMSE 表与 DM 检验结论。

### 可选：LLM 黑板消息开关（`scsim/llm_blackboard.py`）

网页第①页左侧新增「🤖 开启 LLM 黑板消息」开关：
- **默认关闭**：纯数学规则黑板（`TRANSMISSION`），完全可复现，基准结果不受任何影响；
- **开启后**：选择 API 服务商（默认 Moonshot Kimi，兼容 DeepSeek / OpenAI 等 OpenAI 格式 `/chat/completions`），填入 `base_url`、`model` 和 `api_key` 即可。LLM 阅读当前仿真状态并生成三方自然语言喊话与动作提议，经 `feasible()` 前置约束与有界信念推动后作用到仿真；数值结算仍由数学方程完成。
- **省额度且保证归因可比**：黑板消息按月份缓存，14 次（1 主情景 + 13 次反事实归因）仿真共享同一批消息，每月只调 1 次 API。
- **自动回退**：网络超时、Key 错误或返回非合法 JSON 时，自动回退到纯数学黑板并在页面给出提示。API Key 仅发送到本机服务，不写盘保存。
