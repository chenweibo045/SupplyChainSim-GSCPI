"""Ours：多智能体仿真 + 数据同化（nudging）的月度 h=1 预测器。

这就是论文里的 "ours"。设计原则：机制仿真负责**传播与交互**（感知→信念→
决策→转移 + 黑板传导），真实数据通过**同化算子**进入系统，而不是让大模型
直接编数字。

信息集与 backtest.py 的 h=1 口径完全一致：t-1 月末已发布的代理序列。

每个月一步：
  1) 同化（assimilation / nudging）
       - 运输通道：观测 z 分 z_F 把承运人即期运价往观测方向拉
         （c.spot_rate += LAM·(100·(1+NU·z_F) − c.spot_rate)）；
       - PMI 通道：z_F+z_P 合成结构化 Shock  s = KAPPA·relu(z_F+z_P)。
         Shock 是 Step 1 的规范输出格式——离线用真实数据替代 LLM 新闻解析，
         在线运行时换成 LLM 输出即可，同一条代码路径。
  2) 传播：Simulation.step（感知→信念→决策→转移，多智能体交互全在这里）。
  3) 结算：ΔĜ_t = gain_freight·F_t + gain_pmi·P_t。
     结算对增益**严格线性**（settle.gscpi_parts），增益在训练期有界网格拟合
     （非负、步长 0.05、标准化后搜索），测试期只用冻结值——无泄漏。

方向性：s 取 relu(z_F+z_P)，负向（压力缓解）月份 s=0，仿真状态向常态指数衰减，
自动产出负 ΔĜ——不需要给机制硬编码符号。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .dynamics import Shock, Simulation
from . import settle

# 同化超参（固定，不拟合——尺度由结算增益吸收，避免双重调参）
KAPPA = 0.5      # z_P → 冲击严重度的灵敏度
LAM = 0.5        # 运价 nudging 调整速度
NU = 0.30        # 单位 z_F 对应的运价相对变化


def run_assimilation(zF: pd.Series, zP: pd.Series) -> pd.DataFrame:
    """沿时间轴推进一个持续存在的仿真器，返回每月 (F_t, P_t)（单位增益部分和）。

    zF/zP 允许 NaN（早期序列缺失）：NaN 表示"本月无该通道的观测"，
    则该通道不做同化（运价不拉、冲击不加），仿真自由衰减。
    """
    sim = Simulation()
    prev = settle.baseline_indicators()
    Fs, Ps = [], []
    for t in zF.index:
        zf, zp = zF.get(t, np.nan), zP.get(t, np.nan)

        # -- 同化 1：运输通道 nudging --
        if np.isfinite(zf):
            target = 100.0 * (1.0 + NU * float(zf))
            for c in sim.carriers:
                c.spot_rate += LAM * (target - c.spot_rate)

        # -- 同化 2：结构化冲击（PMI 通道 + 运价通道的合成严重度）--
        zsum = 0.0
        if np.isfinite(zp):
            zsum += float(zp)
        if np.isfinite(zf):
            zsum += float(zf)
        s = KAPPA * max(0.0, zsum)
        shock = Shock("Generic", "input_supply", s, 0.0, 2, (), "assim")

        # -- 传播 + 结算 --
        sim.step(shock, rounds=2)
        cur = settle.indicators_from_state(sim)
        dz = settle.delta_z(prev, cur)
        F, P, _ = settle.gscpi_parts(dz)
        Fs.append(F)
        Ps.append(P)
        prev = cur
    return pd.DataFrame({"F": Fs, "P": Ps}, index=zF.index)


def fit_gains_lstsq(fp: pd.DataFrame, dg: pd.Series,
                    train_idx: pd.DatetimeIndex,
                    grid=None) -> tuple[float, float]:
    """在训练期拟合 (gain_freight, gain_pmi)：有界网格搜索最小化 SSE。

    无约束最小二乘在此会退化（F/P 尺度悬殊 → 巨大系数甚至负增益），
    故沿用 backtest.fit_gains 的纪律：非负、上界 1.5、步长 0.05。
    """
    if grid is None:
        grid = np.arange(0.0, 1.51, 0.05)
    m = fp.loc[train_idx].join(dg.rename("dg")).dropna()
    F, P, y = m["F"].values, m["P"].values, m["dg"].values
    # F/P 尺度悬殊，先标准化再网格搜索（预测等价，增益数值可比、不顶界）
    sF, sP = F.std(), P.std()
    Fs = F / sF if sF > 0 else F
    Ps = P / sP if sP > 0 else P
    best = (0.0, 0.0, np.inf)
    for gf in grid:
        for gp in grid:
            sse = float(np.sum((gf * Fs + gp * Ps - y) ** 2))
            if sse < best[2]:
                best = (float(gf), float(gp), sse)
    return best[0] / (sF or 1.0), best[1] / (sP or 1.0)


class AssimilationForecaster:
    """封装：同化仿真 → 冻结增益 → h=1 预测。

    predict(g, zF, zP) 返回全样本预测序列（含训练期，评估时自行切窗口）。
    """

    def __init__(self):
        self.gains: tuple[float, float] | None = None

    def fit(self, g: pd.Series, zF: pd.Series, zP: pd.Series,
            train_end: pd.Timestamp) -> "AssimilationForecaster":
        fp = run_assimilation(zF, zP)
        train_idx = g.index[g.index <= train_end]
        self.gains = fit_gains_lstsq(fp, g.diff(), train_idx)
        self.parts_ = fp
        return self

    def predict(self, g: pd.Series, zF: pd.Series, zP: pd.Series) -> pd.Series:
        if self.gains is None:
            raise RuntimeError("先 fit")
        fp = getattr(self, "parts_", None)
        if fp is None:
            fp = run_assimilation(zF, zP)
        dg_hat = self.gains[0] * fp["F"] + self.gains[1] * fp["P"]
        pred = g.shift(1) + dg_hat
        pred.name = "ours_mas_da"
        return pred
