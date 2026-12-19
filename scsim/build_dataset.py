"""从 datasets/ 的原始抓取文件构建月度代理面板（data/panel_monthly.csv）。

口径（方法学附录用）：
  * 统一月频：日频（BDI/BCTI/BDTI）与周频（Drewry WCI）取月均值；
    OECD BTS 本来就是月频。
  * 运价类（BDI/BCTI/BDTI/WCI）：对数月差分（MoM log diff），与官方 GSCPI
    对运输成本项使用月度变化的口径一致。
  * 景气类（OECD BTS：订单簿 OB→积压代理、产成品库存 FG→库存代理，余额法 PB）：
    一阶差分（PB 本身已季调、近似平稳）。
  * 标准化不在本文件做——benchmark.py 只用训练期 σ 做 z 分（防泄漏），
    本文件只产出原始变动值。

覆盖缺口（如实披露，不填补）：
  * 官方 21 个 PMI 分项需要 ISM/S&P Global 付费数据；本面板用 OECD BTS 作
    开放代理，且 7 大经济体中仅 USA / EA20 / DEU / KOR / GBR(至 2021-03) 可覆盖，
    CHN/JPN/TWN 无公开序列 → 用 NaN 表示缺失，聚合时用 nanmean。
  * WCI 2016-03 起（Harpex 付费，用 WCI 替代）；BCTI/BDTI 2006-09 起；
    BDI 有 1988 年以来的完整日频。
  * 两个空运 BAI 指数无公开渠道，暂缺。

用法：python -m scsim.build_dataset [--raw-dir <path>]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW = ROOT.parent.parent / "datasets"      # 仓库外的一级原始数据目录
OUT = ROOT / "data" / "panel_monthly.csv"


# --------------------------------------------------------------------------- #
# 运输成本
# --------------------------------------------------------------------------- #
def _monthly_mean(dates: pd.Series, values: pd.Series, name: str) -> pd.Series:
    s = pd.Series(values.astype(float).values, index=pd.DatetimeIndex(dates)).sort_index()
    m = s.resample("MS").mean()
    m.index = m.index + pd.offsets.MonthEnd(0)
    m.name = name
    return m


def load_transport(raw: Path) -> pd.DataFrame:
    # BDI：1988 年以来的完整日频（新浪 akshare）
    bdi = pd.read_csv(raw / "baltic_dry_index_BDI_daily_1988.csv")
    bdi.columns = [c.strip() for c in bdi.columns]
    out = _monthly_mean(pd.to_datetime(bdi["日期"]),
                        pd.to_numeric(bdi["最新值"], errors="coerce"),
                        "bdi").to_frame()

    # BCTI / BDTI：2006-09 起的日频（新浪，捆绑文件）
    bun = pd.read_csv(raw / "baltic_bundle_BCI_BHMI_BSI_BDI_HRCI_BCTI_BDTI_daily_2006.csv")
    bun.columns = [c.strip() for c in bun.columns]
    dt = pd.to_datetime(bun["截止日期"])
    out = out.join(_monthly_mean(dt, bun["油轮运价指数成品油运价指数BCTI"], "bcti"))
    out = out.join(_monthly_mean(dt, bun["油轮运价指数原油运价指数BDTI"], "bdti"))

    # Drewry WCI：2011 起的周频（Harpex 的开放替代）
    wci = pd.read_csv(raw / "drewry_wci_container_weekly_2011.csv", parse_dates=["date"])
    out = out.join(_monthly_mean(wci["date"], wci["wci"], "wci"))
    return out


# --------------------------------------------------------------------------- #
# OECD BTS（PMI 分项的开放代理）
# --------------------------------------------------------------------------- #
AREAS = ["USA", "EA20", "GBR", "KOR", "DEU", "JPN", "CHN", "TWN"]   # GSCPI 7 经济体映射
MEASURES = ["OB", "FG"]


def load_oecd(raw: Path) -> pd.DataFrame:
    df = pd.read_csv(raw / "oecd_bts_manufacturing_orderbooks_stocks_monthly.csv",
                     dtype=str, low_memory=False)
    df = df[(df.MEASURE.isin(MEASURES)) & (df.REF_AREA.isin(AREAS))]
    df = df[(df.ACTIVITY == "C") & (df.ADJUSTMENT == "Y") & (df.TRANSFORMATION == "_Z")]
    df["month"] = pd.to_datetime(df.TIME_PERIOD).dt.to_period("M").dt.to_timestamp()
    df["val"] = pd.to_numeric(df.OBS_VALUE, errors="coerce")
    df["col"] = df.MEASURE.str.lower() + "_" + df.REF_AREA.str.lower()
    wide = df.pivot_table(index="month", columns="col", values="val", aggfunc="mean")
    wide = wide.sort_index()
    keep = [c for c in wide.columns if wide[c].notna().sum() >= 60]
    dropped = sorted(set(wide.columns) - set(keep))
    if dropped:
        print(f"[oecd] 覆盖不足 60 期，丢弃: {dropped}")
    return wide[keep]


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def build(raw_dir: Path | None = None, out: Path = OUT) -> pd.DataFrame:
    raw = Path(raw_dir) if raw_dir else DEFAULT_RAW
    if not raw.exists():
        raise SystemExit(f"原始数据目录不存在: {raw}")

    g = pd.read_csv(ROOT / "data" / "gscpi_official.csv", index_col=0, parse_dates=True)
    g.columns = ["gscpi"]
    # 统一对齐到月末（与 data/gscpi_official.csv 的索引约定一致，
    # events.py 的事件月也是月末——月末是本项目全链路的时间戳约定）
    g.index = g.index.to_period("M").to_timestamp() + pd.offsets.MonthEnd(0)
    panel = g.copy()
    print(f"[gscpi] {len(panel)} 期 {panel.index.min():%Y-%m} ~ {panel.index.max():%Y-%m}")

    t = load_transport(raw)
    t = np.log(t).diff()                      # 对数月差分
    panel = panel.join(t.reindex(panel.index))
    for c in ["bdi", "bcti", "bdti", "wci"]:
        n = panel[c].notna().sum()
        first = panel.index[panel[c].notna()][0] if n else None
        print(f"[transport] {c}: {n} 期" + (f"，自 {first:%Y-%m}" if n else ""))

    o = load_oecd(raw)
    o.index = o.index.to_period("M").to_timestamp() + pd.offsets.MonthEnd(0)
    o = o.reindex(panel.index)
    panel = panel.join(o)
    for c in o.columns:
        n = panel[c].notna().sum()
        first = panel.index[panel[c].notna()][0] if n else None
        last = panel.index[panel[c].notna()][-1] if n else None
        print(f"[oecd] {c}: {n} 期（{first:%Y-%m} ~ {last:%Y-%m}）" if n else f"[oecd] {c}: 无数据")

    # 景气类一阶差分（PB 余额法序列）
    for c in o.columns:
        panel[f"d_{c}"] = panel[c].diff()
        panel = panel.drop(columns=[c])

    out.parent.mkdir(exist_ok=True)
    panel.round(6).to_csv(out)
    print(f"\n[write] {out}  ({panel.shape[0]} 行 × {panel.shape[1]} 列)")
    return panel


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=None)
    args = ap.parse_args()
    build(args.raw_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
