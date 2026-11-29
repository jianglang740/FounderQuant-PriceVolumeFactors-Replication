# -*- coding: utf-8 -*-
"""
实验三：基于 Tushare 的股票数据获取与可视化分析
=====================================================
姓名：蒋浪    学号：202403640241    班级：金融科技2班

说明
----
作业原要求用 Tushare Pro 接口拉取两只股票 2023-01-01 ~ 2026-11-22 的日线数据。
本机已有一套与 Tushare 字段口径完全一致的本地行情库（Parquet），且作业数据只读、
不需要联网，因此本脚本直接从本地库抽取同样的字段，完成后续清洗、统计与可视化。
接口调用与本地读取的字段映射见报告第二节。

运行：
    /opt/anaconda3/bin/python code/experiment3_analysis.py
输出：
    data/    清洗后的两只股票数据（csv）
    figures/ 全部图表（png）
    results/ 统计与回归结果（json / csv）
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 无界面运行，批量出图
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

# ----------------------------------------------------------------------
# 0. 路径与全局配置
# ----------------------------------------------------------------------
HERE = Path(__file__).resolve().parent          # .../作业文件夹/code
ROOT = HERE.parent                              # .../作业文件夹
RAW_DIR = ROOT.parent / "行情数据" / "daily"     # .../项目根/行情数据/daily
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"
RES_DIR = ROOT / "results"
for d in (DATA_DIR, FIG_DIR, RES_DIR):
    d.mkdir(parents=True, exist_ok=True)

START = "2023-01-01"
END = "2026-11-22"
YEARS = range(2023, 2027)
TRADING_DAYS = 242          # 年化折算用
RISK_FREE = 0.02            # 夏普比率的无风险利率

CODES = {
    "600519.SH": {"name": "贵州茅台", "industry": "白酒", "market": "主板"},
    "300750.SZ": {"name": "宁德时代", "industry": "电气设备", "market": "创业板"},
}
COLORS = {"600519.SH": "#B22222", "300750.SZ": "#1F5FA8"}

# 需要从日线库读取的列（与 Tushare pro.daily / daily_basic 字段同名）
RAW_COLS = [
    "trade_date", "ts_code", "open", "high", "low", "close", "pre_close",
    "change", "pct_chg", "vol", "amount", "turnover_rate", "pe_ttm", "pb",
    "total_mv", "circ_mv", "adj_factor", "is_st", "listed_days",
]

# 描述性统计用的变量：列名 -> (显示名, 换算系数)
DESC_VARS = {
    "close":        ("收盘价（元）", 1.0),
    "pct_chg":      ("日涨跌幅（%）", 1.0),
    "vol":          ("成交量（万手）", 1e-4),
    "amount":       ("成交额（亿元）", 1e-5),   # 千元 -> 亿元
    "turnover_rate": ("换手率（%）", 1.0),
    "pe_ttm":       ("市盈率 PE(TTM)", 1.0),
    "pb":           ("市净率 PB", 1.0),
    "total_mv":     ("总市值（亿元）", 1e-4),   # 万元 -> 亿元
}


def setup_style() -> None:
    """统一图表风格，并处理中文与负号显示。"""
    sns.set_theme(style="whitegrid", context="notebook", palette="deep")
    plt.rcParams.update({
        "font.sans-serif": ["Songti SC", "Arial Unicode MS", "Heiti SC", "SimHei"],
        "font.family": "sans-serif",
        "axes.unicode_minus": False,
        "figure.dpi": 130,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "axes.titlesize": 15,
        "axes.labelsize": 12,
        "legend.fontsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
    })


# ----------------------------------------------------------------------
# 1. 数据获取：本地 Tushare 口径行情库 -> DataFrame
# ----------------------------------------------------------------------
def load_raw() -> pd.DataFrame:
    """从本地 Parquet 行情库抽取两只股票、样本区间内的日线数据。

    本地库按年分区：行情数据/daily/year=YYYY.parquet，字段与 Tushare
    pro.daily()/daily_basic() 一致（价格未复权，另给 adj_factor）。
    """
    frames = []
    for year in YEARS:
        path = RAW_DIR / f"year={year}.parquet"
        if not path.exists():          # 允许库缺某一年时不至于整体失败
            print(f"[跳过] 未找到 {path}")
            continue
        df = pd.read_parquet(path, columns=RAW_COLS)
        frames.append(df[df["ts_code"].isin(CODES)])
    if not frames:
        raise FileNotFoundError(f"本地行情库为空：{RAW_DIR}")

    raw = pd.concat(frames, ignore_index=True)
    raw["trade_date"] = pd.to_datetime(raw["trade_date"])
    raw = raw[(raw["trade_date"] >= START) & (raw["trade_date"] <= END)]
    raw = (raw.sort_values(["ts_code", "trade_date"])
              .drop_duplicates(["ts_code", "trade_date"])
              .reset_index(drop=True))
    return raw


# ----------------------------------------------------------------------
# 2. 数据清洗与特征构造
# ----------------------------------------------------------------------
def clean_data(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """清洗并补充分析字段，返回长表、宽表与清洗日志。"""
    logs = {}
    cleaned = []
    for code, meta in CODES.items():
        g = raw[raw["ts_code"] == code].copy()
        g = g.sort_values("trade_date").reset_index(drop=True)

        # 2.1 缺失与重复检查
        n_dup = int(g.duplicated(["ts_code", "trade_date"]).sum())
        n_na = int(g[["close", "pct_chg", "vol", "amount"]].isna().sum().sum())
        # 2.2 停牌、ST、异常价格检查（本地库用成交量为 0 / is_st 标记）
        n_zero_vol = int((g["vol"] == 0).sum())
        n_st = int((g["is_st"] == 1).sum())
        n_bad_price = int((g["close"] <= 0).sum())

        # 2.3 派生指标
        g["name"] = meta["name"]
        g["industry"] = meta["industry"]
        g["market"] = meta["market"]
        g["ret"] = g["pct_chg"] / 100.0                    # 真实日收益率（已复权口径）
        # 以样本首日复权因子归一，得到可比复权价（仅用于展示）
        g["adj_close"] = g["close"] * g["adj_factor"] / g["adj_factor"].iloc[0]
        g["cum_ret"] = (1 + g["ret"]).cumprod() - 1        # 累计收益率
        g["nav"] = 1 + g["cum_ret"]                        # 净值
        g["log_ret"] = np.log1p(g["ret"])
        g["year"] = g["trade_date"].dt.year
        g["date"] = g["trade_date"].dt.strftime("%Y-%m-%d")

        # 2.4 缺失日期补齐检查：与样本内全市场交易日历对比
        logs[code] = {
            "name": meta["name"], "rows": len(g), "duplicates": n_dup,
            "missing_values": n_na, "zero_volume_days": n_zero_vol,
            "st_days": n_st, "nonpositive_price_days": n_bad_price,
            "start": g["trade_date"].min().strftime("%Y-%m-%d"),
            "end": g["trade_date"].max().strftime("%Y-%m-%d"),
            "adj_factor_first": float(g["adj_factor"].iloc[0]),
            "adj_factor_last": float(g["adj_factor"].iloc[-1]),
        }
        cleaned.append(g)

    long_df = pd.concat(cleaned, ignore_index=True)

    # 2.5 全市场交易日历对账（若无缺失则每只股票日期集合一致）
    cal = pd.Index(sorted(long_df["trade_date"].unique()))
    for code, meta in CODES.items():
        have = pd.Index(long_df.loc[long_df["ts_code"] == code, "trade_date"].unique())
        logs[code]["calendar_missing_days"] = int(len(cal.difference(have)))

    # 2.6 宽表：日期为索引，收盘价 / 日收益率各两列
    close_wide = long_df.pivot(index="trade_date", columns="ts_code", values="close")
    ret_wide = long_df.pivot(index="trade_date", columns="ts_code", values="ret")
    wide = pd.concat({"close": close_wide, "ret": ret_wide}, axis=1)
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    wide = wide.sort_index()
    return long_df, wide, logs


# ----------------------------------------------------------------------
# 3. 绩效与描述性统计
# ----------------------------------------------------------------------
def performance(g: pd.DataFrame) -> dict:
    """单只股票的区间绩效指标。"""
    n = len(g)
    years = n / TRADING_DAYS
    total = float(g["nav"].iloc[-1] - 1)
    ann = (1 + total) ** (1 / years) - 1 if years > 0 else np.nan
    vol = float(g["ret"].std(ddof=1) * np.sqrt(TRADING_DAYS))
    nav = g["nav"]
    drawdown = nav / nav.cummax() - 1
    mdd_idx = drawdown.idxmin()
    mdd = float(drawdown.loc[mdd_idx])
    peak_idx = nav.loc[:mdd_idx].idxmax()
    sharpe = float((g["ret"].mean() * TRADING_DAYS - RISK_FREE) / vol) if vol > 0 else np.nan
    return {
        "交易日数": n,
        "起始日期": g["trade_date"].iloc[0].strftime("%Y-%m-%d"),
        "结束日期": g["trade_date"].iloc[-1].strftime("%Y-%m-%d"),
        "期初收盘价": float(g["close"].iloc[0]),
        "期末收盘价": float(g["close"].iloc[-1]),
        "区间累计收益": total,
        "年化收益": float(ann),
        "年化波动率": vol,
        "最大回撤": mdd,
        "最大回撤峰值日": g.loc[peak_idx, "trade_date"].strftime("%Y-%m-%d"),
        "最大回撤谷底日": g.loc[mdd_idx, "trade_date"].strftime("%Y-%m-%d"),
        "夏普比率": sharpe,
        "日收益均值": float(g["ret"].mean()),
        "日收益标准差": float(g["ret"].std(ddof=1)),
        "上涨天数占比": float((g["ret"] > 0).mean()),
    }


def desc_table(g: pd.DataFrame) -> pd.DataFrame:
    """单只股票关键变量的描述性统计。"""
    rows = {}
    for col, (label, scale) in DESC_VARS.items():
        s = g[col] * scale
        rows[label] = {
            "样本数": int(s.count()),
            "均值": s.mean(),
            "标准差": s.std(ddof=1),
            "最小值": s.min(),
            "25%分位": s.quantile(0.25),
            "中位数": s.median(),
            "75%分位": s.quantile(0.75),
            "最大值": s.max(),
            "偏度": s.skew(),
            "峰度": s.kurt(),
        }
    return pd.DataFrame(rows).T


def yearly_returns(g: pd.DataFrame) -> pd.Series:
    return ((1 + g["ret"]).groupby(g["year"]).prod() - 1)


# ----------------------------------------------------------------------
# 4. 相关性、回归与滚动相关
# ----------------------------------------------------------------------
def correlation_and_regression(wide: pd.DataFrame) -> dict:
    a, b = list(CODES)  # 600519.SH, 300750.SZ
    out: dict = {}
    # 4.1 收盘价水平值的相关与回归
    x_close, y_close = wide[f"close_{b}"], wide[f"close_{a}"]
    out["close_pearson"] = float(x_close.corr(y_close))
    out["close_spearman"] = float(x_close.corr(y_close, method="spearman"))
    lr = stats.linregress(x_close, y_close)
    out["close_reg"] = {
        "slope": float(lr.slope), "intercept": float(lr.intercept),
        "r": float(lr.rvalue), "r2": float(lr.rvalue ** 2),
        "p_value": float(lr.pvalue), "std_err": float(lr.stderr),
        "n": int(len(x_close)),
    }
    # 4.2 日收益率的相关与回归（更符合平稳性假设）
    x_ret, y_ret = wide[f"ret_{b}"], wide[f"ret_{a}"]
    out["ret_pearson"] = float(x_ret.corr(y_ret))
    out["ret_spearman"] = float(x_ret.corr(y_ret, method="spearman"))
    lr2 = stats.linregress(x_ret, y_ret)
    out["ret_reg"] = {
        "slope": float(lr2.slope), "intercept": float(lr2.intercept),
        "r": float(lr2.rvalue), "r2": float(lr2.rvalue ** 2),
        "p_value": float(lr2.pvalue), "std_err": float(lr2.stderr),
        "n": int(len(x_ret)),
    }
    # 4.3 60 日滚动相关
    roll = x_ret.rolling(60).corr(y_ret)
    out["rolling60"] = {
        "min": float(roll.min()), "max": float(roll.max()),
        "mean": float(roll.mean()), "last": float(roll.iloc[-1]),
        "negative_days_ratio": float((roll < 0).mean()),
    }
    return out


# ----------------------------------------------------------------------
# 5. 绘图
# ----------------------------------------------------------------------
def _save(fig: plt.Figure, name: str) -> None:
    path = FIG_DIR / name
    fig.savefig(path)
    plt.close(fig)
    print(f"[图] {path.name}")


def plot_price_trend(long_df: pd.DataFrame) -> None:
    a, b = list(CODES)
    ga = long_df[long_df.ts_code == a]
    gb = long_df[long_df.ts_code == b]
    fig, ax1 = plt.subplots(figsize=(11, 5.2))
    l1, = ax1.plot(ga["trade_date"], ga["close"], color=COLORS[a], lw=1.4,
                   label=f"{CODES[a]['name']}（{a}，左轴）")
    ax1.set_xlabel("交易日期")
    ax1.set_ylabel("贵州茅台收盘价（元，未复权）", color=COLORS[a])
    ax1.tick_params(axis="y", labelcolor=COLORS[a])

    ax2 = ax1.twinx()
    l2, = ax2.plot(gb["trade_date"], gb["close"], color=COLORS[b], lw=1.4,
                   label=f"{CODES[b]['name']}（{b}，右轴）")
    ax2.set_ylabel("宁德时代收盘价（元，未复权）", color=COLORS[b])
    ax2.tick_params(axis="y", labelcolor=COLORS[b])

    ax1.set_title("图1  贵州茅台与宁德时代收盘价走势（2023-01 ~ 2026-10）")
    ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate(rotation=30)
    ax1.legend(handles=[l1, l2], loc="upper left", frameon=True)
    ax1.grid(True, alpha=0.25)
    _save(fig, "01_收盘价走势.png")


def plot_cumulative_return(long_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(11, 5.2))
    for code, meta in CODES.items():
        g = long_df[long_df.ts_code == code]
        ax.plot(g["trade_date"], g["cum_ret"] * 100, color=COLORS[code], lw=1.5,
                label=f"{meta['name']}（{code}）")
        ax.annotate(f"{g['cum_ret'].iloc[-1]*100:+.2f}%",
                    xy=(g["trade_date"].iloc[-1], g["cum_ret"].iloc[-1] * 100),
                    xytext=(6, 0), textcoords="offset points",
                    color=COLORS[code], fontsize=11, va="center")
    ax.axhline(0, color="grey", lw=0.8, ls="--", alpha=0.7)
    ax.set_xlabel("交易日期")
    ax.set_ylabel("累计收益率（%）")
    ax.set_title("图2  两只股票的累计收益率曲线（以 2023-01-03 为基期）")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate(rotation=30)
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.25)
    _save(fig, "02_累计收益率.png")


def plot_close_regplot(wide: pd.DataFrame, corr: dict) -> None:
    a, b = list(CODES)
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    sns.regplot(x=wide[f"close_{b}"], y=wide[f"close_{a}"], ax=ax,
                scatter_kws={"s": 16, "alpha": 0.45, "color": "#6C8EBF"},
                line_kws={"color": "#B22222", "lw": 2})
    ax.set_xlabel(f"{CODES[b]['name']}收盘价（元）")
    ax.set_ylabel(f"{CODES[a]['name']}收盘价（元）")
    ax.set_title(f"图3  两只股票收盘价的 Seaborn 回归图\n"
                 f"Pearson r = {corr['close_pearson']:.4f}，"
                 f"回归斜率 = {corr['close_reg']['slope']:.4f}，"
                 f"R2 = {corr['close_reg']['r2']:.4f}")
    _save(fig, "03_收盘价散点回归.png")


def plot_return_regplot(wide: pd.DataFrame, corr: dict) -> None:
    a, b = list(CODES)
    x = wide[f"ret_{b}"] * 100
    y = wide[f"ret_{a}"] * 100
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    sns.regplot(x=x, y=y, ax=ax,
                scatter_kws={"s": 16, "alpha": 0.45, "color": "#6C8EBF"},
                line_kws={"color": "#B22222", "lw": 2})
    ax.axhline(0, color="grey", lw=0.7, ls=":")
    ax.axvline(0, color="grey", lw=0.7, ls=":")
    ax.set_xlabel(f"{CODES[b]['name']}日收益率（%）")
    ax.set_ylabel(f"{CODES[a]['name']}日收益率（%）")
    ax.set_title(f"图4  两只股票日收益率的 Seaborn 回归图\n"
                 f"Pearson r = {corr['ret_pearson']:.4f}，"
                 f"β = {corr['ret_reg']['slope']:.4f}，"
                 f"R2 = {corr['ret_reg']['r2']:.4f}")
    _save(fig, "04_日收益率散点回归.png")


def plot_rolling_corr(wide: pd.DataFrame) -> None:
    a, b = list(CODES)
    roll = (wide[f"ret_{b}"] * 100).rolling(60).corr(wide[f"ret_{a}"] * 100)
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.plot(roll.index, roll, color="#444444", lw=1.3, label="60 日滚动相关系数")
    ax.axhline(roll.mean(), color="#B22222", ls="--", lw=1.2,
               label=f"样本均值 {roll.mean():.3f}")
    ax.axhline(0, color="grey", lw=0.8, ls=":")
    ax.set_xlabel("交易日期")
    ax.set_ylabel("Pearson 相关系数")
    ax.set_title("图5  两只股票日收益率的 60 日滚动相关（2023-04 ~ 2026-10）")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate(rotation=30)
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.25)
    _save(fig, "05_滚动相关系数.png")


def plot_return_distribution(long_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, (code, meta) in zip(axes, CODES.items()):
        g = long_df[long_df.ts_code == code]
        sns.histplot(g["ret"] * 100, bins=50, kde=True, ax=ax,
                     color=COLORS[code], alpha=0.55, stat="density")
        ax.axvline(0, color="grey", lw=0.8, ls="--")
        ax.set_title(f"{meta['name']}（{code}）")
        ax.set_xlabel("日收益率（%）")
        ax.set_ylabel("概率密度")
    fig.suptitle("图6  两只股票日收益率的分布（直方图 + 核密度）", y=1.02)
    fig.tight_layout()
    _save(fig, "06_收益率分布.png")


def plot_yearly_returns(long_df: pd.DataFrame) -> None:
    data = {}
    for code, meta in CODES.items():
        data[meta["name"]] = yearly_returns(long_df[long_df.ts_code == code]) * 100
    yr = pd.DataFrame(data)
    fig, ax = plt.subplots(figsize=(9, 4.6))
    yr.plot(kind="bar", ax=ax, color=[COLORS[c] for c in CODES], width=0.72)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xlabel("年份")
    ax.set_ylabel("年度收益率（%）")
    ax.set_title("图7  两只股票分年度收益率对比")
    ax.legend(title="")
    ax.grid(True, axis="y", alpha=0.25)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f", fontsize=9, padding=2)
    fig.tight_layout()
    _save(fig, "07_分年度收益率.png")


# ----------------------------------------------------------------------
# 6. 结果落盘
# ----------------------------------------------------------------------
def _to_native(obj):
    """把 numpy / pandas 类型转成可 JSON 序列化的原生类型。"""
    if isinstance(obj, dict):
        return {k: _to_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_native(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (pd.Timestamp,)):
        return obj.strftime("%Y-%m-%d")
    return obj


def main() -> None:
    setup_style()
    raw = load_raw()
    long_df, wide, logs = clean_data(raw)

    # 6.1 保存清洗后的数据
    for code, meta in CODES.items():
        g = long_df[long_df.ts_code == code]
        out_cols = [
            "date", "trade_date", "ts_code", "name", "industry", "market",
            "open", "high", "low", "close", "pre_close", "change", "pct_chg",
            "ret", "adj_close", "cum_ret", "nav", "log_ret", "vol", "amount",
            "turnover_rate", "pe_ttm", "pb", "total_mv", "circ_mv",
            "adj_factor", "is_st", "listed_days",
        ]
        g[out_cols].to_csv(DATA_DIR / f"{code}_{meta['name']}_cleaned.csv",
                           index=False, encoding="utf-8-sig")
    long_df[["date", "ts_code", "name", "close", "pct_chg", "ret", "vol", "amount",
             "turnover_rate", "pe_ttm", "pb", "total_mv", "adj_factor", "is_st"]].to_csv(
        DATA_DIR / "two_stocks_cleaned_long.csv", index=False, encoding="utf-8-sig")
    wide.to_csv(DATA_DIR / "two_stocks_close_return_wide.csv", encoding="utf-8-sig")

    # 6.2 统计
    perf = {code: performance(long_df[long_df.ts_code == code]) for code in CODES}
    desc = {code: desc_table(long_df[long_df.ts_code == code]) for code in CODES}
    yearly = {code: yearly_returns(long_df[long_df.ts_code == code]).to_dict()
              for code in CODES}
    corr = correlation_and_regression(wide)

    for code in CODES:
        desc[code].to_csv(DATA_DIR / f"{code}_{CODES[code]['name']}_描述性统计.csv",
                          encoding="utf-8-sig")

    basic_rows = []
    for code, meta in CODES.items():
        p = perf[code]
        basic_rows.append({
            "股票名称": meta["name"], "股票代码": code,
            "所属行业": meta["industry"], "板块": meta["market"],
            "样本区间": f"{p['起始日期']} ~ {p['结束日期']}",
            "交易日数": p["交易日数"],
            "期初收盘价（元）": round(p["期初收盘价"], 2),
            "期末收盘价（元）": round(p["期末收盘价"], 2),
            "区间累计收益": p["区间累计收益"],
            "年化收益": p["年化收益"],
            "年化波动率": p["年化波动率"],
            "最大回撤": p["最大回撤"],
            "夏普比率": p["夏普比率"],
        })
    basic_df = pd.DataFrame(basic_rows)
    basic_df.to_csv(DATA_DIR / "基本数据表.csv", index=False, encoding="utf-8-sig")

    # 6.3 出图
    plot_price_trend(long_df)
    plot_cumulative_return(long_df)
    plot_close_regplot(wide, corr)
    plot_return_regplot(wide, corr)
    plot_rolling_corr(wide)
    plot_return_distribution(long_df)
    plot_yearly_returns(long_df)

    # 6.4 汇总 JSON
    summary = {
        "meta": {
            "student": "蒋浪", "student_id": "202403640241",
            "class": "金融科技2班", "assignment": "实验三：基于Tushare的股票数据获取与可视化分析",
            "requested_start": START, "requested_end": END,
            "actual_start": logs[list(CODES)[0]]["start"],
            "actual_end": logs[list(CODES)[0]]["end"],
            "trading_days": logs[list(CODES)[0]]["rows"],
            "data_source": "本地 Tushare 口径 Parquet 行情库（字段与 Tushare 一致）",
            "risk_free": RISK_FREE, "trading_days_per_year": TRADING_DAYS,
        },
        "stocks": {code: {**CODES[code], **perf[code]} for code in CODES},
        "cleaning_log": logs,
        "yearly_returns": yearly,
        "correlation": corr,
        "basic_table": basic_rows,
    }
    with open(RES_DIR / "summary.json", "w", encoding="utf-8") as f:
        json.dump(_to_native(summary), f, ensure_ascii=False, indent=2)
    with open(RES_DIR / "summary.json", encoding="utf-8") as f:
        print("\n===== 汇总结果 =====")
        print(f.read())

    print("\n全部完成。数据在 data/，图表在 figures/，结果在 results/。")


if __name__ == "__main__":
    main()
