"""端到端基准评测：真实数据面板 + 训练/测试集 + baselines + ours。

协议（写进论文）：
  * 目标变量：官方 GSCPI（346 期，1998-01 ~ 2026-10）。
  * 训练/测试切分：train = 1998-01 ~ 2019-12（264 期），
    test  = 2020-01 ~ 2026-10（82 期）。
    切分点选在新冠疫情前：测试期覆盖疫情冲击、苏伊士堵塞、俄乌、
    上海封控、红海绕行、关税升级等全部重大事件，是真正意义上的样本外。
  * 防泄漏纪律：
      - z 分只用训练期 σ；
      - ours 的结算增益只在训练期拟合（lstsq），测试期冻结；
      - 事件增益只用训练期事件（2011-03 / 2011-10 / 2018-07）拟合；
      - ar1_diff 是扩张窗（t 时点只用 <t 的数据），见 backtest.baselines。
  * 任务：h=1 预测 GSCPI 水平（信息集 = t-1 月末已发布数据）。

模型：
  baselines : naive / drift3 / meanrev_0.9 / ar1_diff（backtest.baselines）
              ridge（z_F, z_P, Δg_{t-1} 的岭回归，纯统计参照）
  ours      : ours_mas_da  —— 多智能体仿真 + 数据同化（ours.py）
              ours_event   —— 事件驱动机制预测（训练期事件拟合增益，
                               测试期事件月叠加在 naive 上）

用法：python -m scsim.benchmark
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import backtest as bt
from . import events as ev
from . import ours as ours_mod

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
RES.mkdir(exist_ok=True)

TRAIN_END = pd.Timestamp("2019-12-01")   # 面板索引为月初
TEST_START = pd.Timestamp("2020-01-01")
PANEL = ROOT / "data" / "panel_monthly.csv"

FREIGHT_COLS = ["bdi", "bcti", "bdti", "wci"]
# OECD BTS 可得的经济体代理（USA/EA20/DEU/GBR/KOR；CHN/JPN/TWN 无公开序列）
PMI_COLS = ["d_ob_usa", "d_fg_usa", "d_ob_ea20", "d_fg_ea20",
            "d_ob_deu", "d_fg_deu", "d_ob_kor", "d_fg_kor",
            "d_ob_gbr", "d_fg_gbr"]


# --------------------------------------------------------------------------- #
# 数据
# --------------------------------------------------------------------------- #
def load_panel(path: Path = PANEL) -> pd.DataFrame:
    if not path.exists():
        from . import build_dataset
        build_dataset.build()
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    return df.sort_index()


def make_z(panel: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """原始变动 → z 分（σ 只用训练期）；z_F=运输通道，z_P=PMI 代理通道。"""
    train = panel[panel.index <= TRAIN_END]
    zf_cols, zp_cols = [], []
    for c in FREIGHT_COLS:
        if c in panel:
            z = panel[c] / train[c].std()
            zf_cols.append(z)
    for c in PMI_COLS:
        if c in panel:
            z = panel[c] / train[c].std()
            zp_cols.append(z)
    def _nanmean(cols: list[pd.Series]) -> pd.Series:
        df = pd.concat(cols, axis=1)
        return df.mean(axis=1, skipna=True).where(df.notna().any(axis=1))

    zF, zP = _nanmean(zf_cols), _nanmean(zp_cols)
    zF.name, zP.name = "zF", "zP"
    return zF, zP


# --------------------------------------------------------------------------- #
# ridge 统计参照（纯数据驱动，不含机制）
# --------------------------------------------------------------------------- #
def ridge_forecast(g: pd.Series, zF: pd.Series, zP: pd.Series,
                   lam: float = 1.0) -> pd.Series:
    dg = g.diff()
    X = pd.DataFrame({"zF": zF, "zP": zP, "dg1": dg.shift(1)})
    Xz = X.fillna(0.0)
    tr = g.index[g.index <= TRAIN_END]
    m = dg.loc[tr].notna()
    Xtr, ytr = Xz.loc[tr][m].values, dg.loc[tr][m].values
    A = Xtr.T @ Xtr + lam * np.eye(Xtr.shape[1])
    beta = np.linalg.solve(A, Xtr.T @ ytr)
    pred = g.shift(1) + Xz.values @ beta
    return pd.Series(pred, index=g.index, name="ridge")


# --------------------------------------------------------------------------- #
# ours：事件驱动（训练期事件拟合增益，测试期事件月叠加）
# --------------------------------------------------------------------------- #
def ours_event_forecast(g: pd.Series) -> pd.Series:
    parts = bt.event_parts(ev.EVENTS, months=3)
    actual = bt.event_actual(g, ev.EVENTS, months=3)
    train_keys = [k for k in actual
                  if pd.Timestamp(parts[k]["event"].month) <= TRAIN_END]
    test_keys = [k for k in actual
                 if pd.Timestamp(parts[k]["event"].month) > TRAIN_END]
    gf, gp, _ = bt.fit_gains(parts, actual, train_keys)
    pred = bt.hybrid_series(g, parts, test_keys, gf, gp)
    pred.name = "ours_event"
    return pred, {"gains": [gf, gp], "train_events": train_keys,
                  "test_events": test_keys}


# --------------------------------------------------------------------------- #
# 窗口内指标
# --------------------------------------------------------------------------- #
def metrics_on(pred: pd.Series, g: pd.Series, start: pd.Timestamp) -> dict:
    df = pd.concat({"p": pred, "a": g, "last": g.shift(1)}, axis=1)
    df = df[df.index >= start].dropna(subset=["p", "a"])
    err = df["p"] - df["a"]
    dp, da = df["p"] - df["last"], df["a"] - df["last"]
    nz = dp.abs() > 1e-9
    m = da.abs() >= 0.05
    big = da.abs() >= 0.3
    dir_all = float(((np.sign(dp[m]) == np.sign(da[m])) & nz[m]).mean()) if nz[m].any() else np.nan
    dir_big = float(((np.sign(dp[big]) == np.sign(da[big])) & nz[big]).mean()) if nz[big].any() else np.nan
    naive_mae = float(da.abs().mean())
    return {"n": len(df), "rmse": round(float(np.sqrt((err ** 2).mean())), 4),
            "mae": round(float(err.abs().mean()), 4),
            "mase": round(float(err.abs().mean() / naive_mae), 4),
            "dir_all": round(dir_all, 4), "dir_big": round(dir_big, 4)}


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main() -> int:
    print("=" * 74)
    print("SupplyChainSim-GSCPI · 真实数据基准评测（train ≤2019 / test 2020~）")
    print("=" * 74)

    panel = load_panel()
    g = panel["gscpi"].astype(float)
    zF, zP = make_z(panel)
    print(f"\n[1] 面板 {panel.index.min():%Y-%m} ~ {panel.index.max():%Y-%m}，"
          f"{len(panel)} 期；train ≤{TRAIN_END:%Y-%m}，test ≥{TEST_START:%Y-%m}")
    print(f"    z_F 覆盖 {int(zF.notna().sum())} 期，z_P 覆盖 {int(zP.notna().sum())} 期"
          f"（σ 均只用训练期）")

    # --- baselines ---
    preds: dict[str, pd.Series] = {k: v for k, v in bt.baselines(g).items()
                                   if "DO_NOT_USE" not in k}
    preds["ridge"] = ridge_forecast(g, zF, zP)

    # --- ours ---
    print("\n[2] 运行数据同化仿真（全时间轴一次，含训练期）…")
    f_ours = ours_mod.AssimilationForecaster().fit(g, zF, zP, TRAIN_END)
    preds["ours_mas_da"] = f_ours.predict(g, zF, zP)
    print(f"    同化增益（训练期拟合）: gain_freight={f_ours.gains[0]:.3f} "
          f"gain_pmi={f_ours.gains[1]:.3f}")

    preds["ours_event"], ev_info = ours_event_forecast(g)
    print(f"    事件增益（训练期事件拟合）: {ev_info['gains']}")
    print(f"    训练事件 {ev_info['train_events']} → 测试事件 {ev_info['test_events']}")

    # --- 测试期指标 ---
    print(f"\n[3] 测试期指标（{TEST_START:%Y-%m} 起，n={metrics_on(preds['naive'], g, TEST_START)['n']}）")
    rows = {k: metrics_on(p, g, TEST_START) for k, p in preds.items()}
    table = pd.DataFrame(rows).T
    table = table.sort_values("rmse")
    print(table.to_string())

    # --- Diebold-Mariano：ours_mas_da vs 最强基线 ---
    e_ours = (preds["ours_mas_da"] - g).loc[lambda s: s.index >= TEST_START].dropna()
    e_naive = (preds["naive"] - g).loc[lambda s: s.index >= TEST_START].dropna()
    e_ridge = (preds["ridge"] - g).loc[lambda s: s.index >= TEST_START].dropna()
    dm_naive = bt.dm_test(e_ours, e_naive) if len(e_ours) and len(e_naive) else np.nan
    dm_ridge = bt.dm_test(e_ours, e_ridge) if len(e_ours) and len(e_ridge) else np.nan
    print(f"\n[4] DM 统计量（ours_mas_da − 基线，负值=ours 更优）:")
    print(f"    vs naive : {dm_naive:+.2f}")
    print(f"    vs ridge : {dm_ridge:+.2f}")

    # --- 输出 ---
    table.to_csv(RES / "benchmark_test.csv")
    out = pd.DataFrame({"gscpi": g, **{k: v for k, v in preds.items()}})
    out.round(4).to_csv(RES / "test_predictions.csv")
    summary = {
        "protocol": {"train": f"1998-01 ~ {TRAIN_END:%Y-%m}", "h": 1,
                     "test": f"{TEST_START:%Y-%m} ~ {panel.index.max():%Y-%m}",
                     "z_sigma": "train-only",
                     "gains_fit": "train-only bounded grid (nonneg, std-scaled)"},
        "ours_mas_da_gains": {"gain_freight": round(f_ours.gains[0], 4),
                              "gain_pmi": round(f_ours.gains[1], 4)},
        "ours_event": ev_info,
        "dm": {"vs_naive": round(dm_naive, 3), "vs_ridge": round(dm_ridge, 3)},
        "coverage_notes": [
            "PMI 分项用 OECD BTS 代理：USA/EA20/DEU/KOR + GBR(至2021-03)；CHN/JPN/TWN 无公开序列",
            "WCI 2016-03 起（Harpex 付费替代）；BCTI/BDTI 2006-09 起；BDI 1988 起",
            "空运 BAI 缺失",
        ],
    }
    (RES / "benchmark_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\n[5] 结果写入 {RES}/benchmark_test.csv, test_predictions.csv, benchmark_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
