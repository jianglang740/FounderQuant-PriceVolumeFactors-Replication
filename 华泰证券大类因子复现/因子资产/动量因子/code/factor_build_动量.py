# -*- coding: utf-8 -*-
"""
华泰「动量大类」因子构建
========================
依据：华泰证券《华泰单因子测试之动量类因子——华泰多因子系列之四》（2016-12-20，含改进动量）。

子因子（N=1,3,6,12 个月，月按 21/63/126/252 个交易日近似）：
    return_Nm          个股最近 N 个月收益率
    wgt_return_Nm      日收益率以日换手率加权的算术平均
    exp_wgt_return_Nm  日收益率以 turn_d × exp(-x_d/(N/4)) 加权，x_d 为距截面日的交易日数
    HAlpha             个股 60 个月月收益对市场月收益回归的截距项
                       （本仓库无沪指，市场收益用全 A 流通市值加权月收益代理，列名标注 proxy）

口径：
  - 收益率用后复权 close_adj；
  - 换手率默认 turnover_rate_f（自由流通口径）；权重用原始百分数，比例不变；
  - 所有滚动窗口按个股自身交易日推进，停牌日不占窗口；
  - 月频值只在市场月末取截面，再 ffill 到日频；月末行恢复当月值；
  - HAlpha 需要 60 个月预热，构建时额外加载样本开始前 5 年数据，输出仍从样本起点开始。

运行：
  python factor_build_动量.py
  python factor_build_动量.py --limit-days 20
  python factor_build_动量.py --limit-months 3
  python factor_build_动量.py --exclude-bj
"""

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import data_loader as dl  # noqa: E402

t0 = time.time()


def log(msg):
    print(f'[{time.time() - t0:7.1f}s] {msg}', flush=True)


BASE = os.path.dirname(_HERE)
FCT_OUT = os.path.join(BASE, 'fct_df.parquet')

HORIZONS = [('1m', 21), ('3m', 63), ('6m', 126), ('12m', 252)]
FCT_COLS = ([f'fct_return_{l}' for l, _ in HORIZONS]
            + [f'fct_wgt_return_{l}' for l, _ in HORIZONS]
            + [f'fct_exp_wgt_return_{l}' for l, _ in HORIZONS]
            + ['fct_halpha'])


def month_end_dates(index):
    dates = pd.Index(index.get_level_values('trade_date').unique()).sort_values()
    return pd.Series(dates, index=dates).groupby(dates.to_period('M')).max().to_numpy()


def exwgt_series(x, den, n, Nd):
    """有限窗口指数加权均值：Σ_{d=t-Nd+1..t} decay^(t-d) * x_d / Σ ... den_d。

    x/den 为日序列（已按 ts_code 分组、按 trade_date 排序）；n 为组内序号（1 起）。
    用 ewm 的解析截断实现，避免 rolling.apply 的 Python 逐窗开销。
    """
    k = Nd / 4.0
    alpha = 1.0 - np.exp(-1.0 / k)
    decay = np.exp(-1.0 / k)
    S = (1.0 - decay ** n) / alpha
    ex = x.groupby(level='ts_code', sort=False).transform(
        lambda s: s.ewm(alpha=alpha, adjust=False).mean())
    et = den.groupby(level='ts_code', sort=False).transform(
        lambda s: s.ewm(alpha=alpha, adjust=False).mean())
    Nx = ex * S
    Nt = et * S
    dN = decay ** Nd
    Nx_s = Nx.groupby(level='ts_code', sort=False).shift(Nd)
    Nt_s = Nt.groupby(level='ts_code', sort=False).shift(Nd)
    num = Nx - dN * Nx_s
    den_win = Nt - dN * Nt_s
    out = num / den_win.where(den_win > 0)
    out = out.where(n >= Nd)
    return out


def compute_halpha(mclose, mv):
    """60 个月滚动回归截距；市场收益 = 全 A 流通市值加权。"""
    mret = mclose.pct_change(fill_method=None)
    mkt = (mret * mv).sum(axis=1, skipna=True) / mv.where(mret.notna()).sum(axis=1, skipna=True)
    roll = mret.rolling(60, min_periods=60)
    mean_y = roll.mean()
    mean_x = mkt.rolling(60, min_periods=60).mean()
    cov = roll.cov(mkt)
    var = mkt.rolling(60, min_periods=60).var()
    beta = cov.div(var, axis=0)
    alpha = mean_y.sub(beta.mul(mean_x, axis=0))
    s = alpha.stack()
    s.index.names = ['trade_date', 'ts_code']
    return s.rename('fct_halpha')


def to_daily_and_ffill(monthly, panel_index, mends, cols):
    out = monthly.reindex(panel_index).groupby(level='ts_code', sort=False).ffill()
    out = out.reindex(panel_index)
    for d in mends:
        day_mask = out.index.get_level_values('trade_date') == d
        if not day_mask.any():
            continue
        idx_day = out.index[day_mask]
        block = monthly.reindex(idx_day)[cols]
        out.loc[idx_day, cols] = block.to_numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--start', default=dl.START)
    ap.add_argument('--end', default=dl.END)
    ap.add_argument('--limit-days', type=int, default=None)
    ap.add_argument('--limit-months', type=int, default=None)
    ap.add_argument('--exclude-bj', action='store_true')
    args = ap.parse_args()

    start_ts = pd.Timestamp(args.start)
    warm_start = (start_ts - pd.DateOffset(years=5)).strftime('%Y-%m-%d')
    log(f'Step 1 读取日频面板（含 {warm_start} 起 5 年预热） ...')
    p = dl.load_price_panel(start=warm_start, end=args.end,
                            cols=['close_adj', 'turnover_rate_f', 'circ_mv'],
                            exclude_bj=args.exclude_bj, verbose=True)
    p = p.reset_index().sort_values(['ts_code', 'trade_date']).set_index(['trade_date', 'ts_code'])

    mends = month_end_dates(p.index)
    mend_mask = p.index.get_level_values('trade_date').isin(set(mends))
    log(f'市场月末: {len(mends)} 个 ({pd.Timestamp(mends[0]).date()} ~ {pd.Timestamp(mends[-1]).date()})')

    log('Step 2 日频动量因子 ...')
    g = p.groupby(level='ts_code', sort=False)
    r = g['close_adj'].pct_change(fill_method=None)
    tr = p['turnover_rate_f'].astype(float).fillna(0.0)
    r0 = r.fillna(0.0)
    n = g.cumcount() + 1

    parts = {}
    for label, Nd in HORIZONS:
        ret = p['close_adj'] / g['close_adj'].shift(Nd) - 1.0
        num = (r0 * tr).groupby(level='ts_code', sort=False).transform(
            lambda s: s.rolling(Nd, min_periods=Nd).sum())
        den = tr.groupby(level='ts_code', sort=False).transform(
            lambda s: s.rolling(Nd, min_periods=Nd).sum())
        wgt = num / den.where(den > 0)
        exw = exwgt_series(r0 * tr, tr, n, Nd)
        parts[f'fct_return_{label}'] = ret[mend_mask]
        parts[f'fct_wgt_return_{label}'] = wgt[mend_mask]
        parts[f'fct_exp_wgt_return_{label}'] = exw[mend_mask]
        log(f'  {label}: return/wgt/exp_wgt 完成')

    log('Step 3 HAlpha（60 月滚动回归，市场收益用全 A 流通市值加权代理） ...')
    m = p[mend_mask]
    mclose = m['close_adj'].unstack('ts_code')
    mv = m['circ_mv'].unstack('ts_code')
    halpha = compute_halpha(mclose, mv)

    monthly = pd.DataFrame(parts).sort_index()
    monthly['fct_halpha'] = halpha.reindex(monthly.index)
    monthly = monthly[FCT_COLS].dropna(how='all')
    log(f'月末面板（含预热）: {len(monthly):,} 行 × {monthly.shape[1]} 列')

    # 只保留样本区间
    panel_out = p[p.index.get_level_values('trade_date') >= start_ts]
    monthly_out = monthly[monthly.index.get_level_values('trade_date') >= start_ts]

    if args.limit_days:
        dates = pd.Index(panel_out.index.get_level_values('trade_date').unique()).sort_values()
        keep = set(dates[:args.limit_days])
        panel_out = panel_out[panel_out.index.get_level_values('trade_date').isin(keep)]
        monthly_out = monthly_out[monthly_out.index.get_level_values('trade_date').isin(keep)]
        log(f'冒烟：只保留前 {args.limit_days} 个交易日')
    if args.limit_months:
        dates = pd.Index(panel_out.index.get_level_values('trade_date').unique()).sort_values()
        mends_out = pd.Series(dates, index=dates).groupby(dates.to_period('M')).max().to_numpy()
        if len(mends_out) > args.limit_months:
            cutoff = mends_out[args.limit_months - 1]
            panel_out = panel_out[panel_out.index.get_level_values('trade_date') <= cutoff]
            monthly_out = monthly_out[monthly_out.index.get_level_values('trade_date') <= cutoff]
            log(f'冒烟：只保留前 {args.limit_months} 个月末，截至 {pd.Timestamp(cutoff).date()}')

    log('Step 4 月频 -> 日频 ffill ...')
    fct_full = to_daily_and_ffill(monthly_out, panel_out.index, month_end_dates(panel_out.index), FCT_COLS)

    tags = []
    if args.limit_days:
        tags.append(f'smoke_{args.limit_days}d')
    if args.limit_months:
        tags.append(f'smoke_{args.limit_months}m')
    if args.exclude_bj:
        tags.append('exclude_bj')
    out_path = FCT_OUT if not tags else os.path.join(BASE, 'fct_df.' + '.'.join(tags) + '.parquet')

    tmp = out_path + '.tmp'
    fct_full.to_parquet(tmp)
    os.replace(tmp, out_path)
    log(f'已保存 {out_path}: {fct_full.shape}, 非 NaN 占比 {fct_full.notna().mean().mean():.4f}')

    print('\n=== 列非空占比（日频 ffill 后） ===')
    print(fct_full.notna().mean().round(4).to_string())
    if len(monthly_out):
        last = monthly_out.index.get_level_values('trade_date').max()
        print(f'\n=== 最后一个月末({pd.Timestamp(last).date()}) 截面 ===')
        print(monthly_out.xs(last, level='trade_date')[FCT_COLS]
              .describe().loc[['mean', 'std', 'count']].T.round(6).to_string())


if __name__ == '__main__':
    main()
