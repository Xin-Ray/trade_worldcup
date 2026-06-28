# wcbet — 世界杯赛中赔率量化纸面交易系统

一个研究/教育用途的**模拟(paper)交易系统**:接交易所赔率 + 足球比赛状态,跑预测模型,
用 **value 下注 + Kelly 资金管理 + green-up 对冲** 来减少亏损概率、放大盈利概率。
**不接真钱**,实时数据权限需用户依所在司法辖区合法获取。

> ⚠️ **诚实前提**:策略数学(Kelly/对冲/Dutching)已解决且稳健;但长期盈亏取决于
> **预测模型是否真的比市场更准**。否则佣金 + 买卖价差会让你必亏。本系统的首要可验证
> 目标是**量化每个模型相对市场隐含概率是否真有 edge**,而非假装稳赚。中国大陆体育博彩
> 非法;本项目仅作模拟/研究,不提供绕过 geo 限制的手段。

## 已实现(Phase 1 离线核心,全部有测试,无需任何网络/账户即可运行)

| 模块 | 文件 | 作用 |
|---|---|---|
| 数据类型 | `src/wcbet/common/types.py` | `MarketSnapshot` / `MatchState` / `GameTick` / `Probabilities` |
| 赔率→概率 | `src/wcbet/models/market_implied.py` | 去 overround 抽水(basic / power / Shin) |
| 泊松核心 | `src/wcbet/models/poisson.py` | 比分分布(含 Dixon-Coles 修正)+ **赛中条件胜平负** |
| 赛中模型 | `src/wcbet/models/inplay.py` | Dixon-Robinson 风格:剩余强度 × 当前比分 × 红牌调整 |
| 市场基线 | `src/wcbet/models/market.py` | 直接用市场价做"诚实基线"(模型必须击败它) |
| 模型注册/对比 | `src/wcbet/models/base.py` | 同一 tick 跑多模型,供对比 |
| 公平价 | `src/wcbet/pricing/fair_price.py` | 交易所 back/lay 成交量加权中间价 |
| Edge/EV | `src/wcbet/pricing/edge.py` | 比较模型 vs 市场,找 value back |
| Kelly | `src/wcbet/strategy/kelly.py` | 分数 Kelly 下注比例 |
| Dutching | `src/wcbet/strategy/dutching.py` | 在多结果间均衡分配 + 套利检测 |
| 对冲 green-up | `src/wcbet/strategy/hedging.py` | 赔率移动后锁定利润/限亏 |
| 纸面账本 | `src/wcbet/execution/paper_broker.py` | 持仓与结算 P&L(佣金仅计净赢) |
| 策略引擎 | `src/wcbet/strategy/engine.py` | value 进场 + green-up 出场 |
| 评估指标 | `src/wcbet/backtest/metrics.py` | Brier / log-loss / 校准曲线 |
| 合成比赛模拟器 | `src/wcbet/backtest/simulator.py` | 可控市场效率/偏差,离线验证 |
| 回测+对比 | `src/wcbet/backtest/runner.py` | 多模型对比报告(校准 + ROI + 回撤) |
| 端到端 demo | `examples/germany_ecuador_demo.py` | 复现"德国 vs 厄瓜多尔"完整决策与 P&L |
| 回测对比 demo | `examples/backtest_demo.py` | oracle vs 市场:高效 vs 有偏市场 |

## 快速开始

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt

pytest                           # 跑全部单元测试(79 passed)
python examples/germany_ecuador_demo.py   # 交易场景:进场 + green-up 锁利
python examples/backtest_demo.py          # 回测:模型 vs 市场,高效 vs 有偏市场
```

demo 会展示:模型发现德国有 value → 下注 → 进球后 green-up 把利润锁在**所有结果**上 →
厄瓜多尔扳平也无法让交易变亏(对冲版 +1.14 vs 不对冲版 -6.06)。

## 已完成:回测/对比框架(Phase 3,合成数据)

`backtest/` 已能离线回答"模型到底有没有 edge":合成比赛模拟器可调市场效率/偏差,
回测引擎产出各模型的 Brier/log-loss/校准 + 策略 ROI/P&L/最大回撤。已验证两条铁律:
高效市场无人能赢(0 下注/P&L=0),有偏市场只有真正偏离市场的模型才盈利。
**接真实历史数据时,只需把 `simulate_match` 换成历史流回放,框架其余部分不变。**

## 尚未实现(后续阶段,见计划文件)

- **Phase 2 数据接入**:Betfair Exchange Streaming(`betfairlightweight`/`flumine`,
  `paper_trade` 实时纸面)+ football-data.org 比赛状态轮询 + 两路 feed 时间对齐器。
  *Betfair API 不提供比分/分钟/红牌,必须接第二数据源。*
- **Phase 3+ 真实回测**:`FlumineSimulation` 回放历史世界杯流文件,替换合成模拟器,
  对真实 Dixon-Coles/Elo 模型做样本外校准与策略评估。
- **Phase 4 实时纸面**:切到实时源(需 Live key + 已验证账户 + 允许地区)。
- **Phase 5 Web 仪表盘**:FastAPI + WebSocket,实时赔率表 + 多模型概率 + 信号 + P&L 曲线。

## 关键现实约束

- 真实时 Betfair 流需 Live app key + 已验证已充值账户 + 允许地区(UK/IE/MT);
  免费 Delayed key 为 ~3 分钟延迟,赛中无用。
- 交易所成本是**佣金**(净赢 ~2–5%),非庄家抽水;不限制赢家(P2P),约束是流动性。
- 回测忽略自身市场冲击 → 纸面 P&L 比实盘乐观,薄盘赛中尤甚。
- 赛中概率是估计 → 默认用**分数 Kelly**,避免高估 edge 时过注。
