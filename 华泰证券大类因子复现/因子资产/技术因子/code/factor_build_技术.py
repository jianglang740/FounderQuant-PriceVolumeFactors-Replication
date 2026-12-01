# -*- coding: utf-8 -*-
"""
华泰「技术大类」因子构建
========================
依据：华泰证券《华泰单因子测试之海量技术因子——华泰多因子系列之十一》（2019-05-21）。

本阶段复现研报筛选出的 7 个有效 Alpha：
    Alpha3 / Alpha13 / Alpha15 / Alpha16 / Alpha44 / Alpha50 / Alpha55

口径：
  - OPEN/CLOSE/HIGH/LOW 用后复权价（open/high/low/close × adj_factor）；
  - VOLUME 用原始成交量；VWAP = amount×10/vol × adj_factor（amount 千元、vol 手）；
  - rank = 每日截面分位数；correlation/covariance/ts_min/ts_max/sum 均为个股时序滚动；
  - 所有因子按研报公式实现，不预设方向；方向由回测框架的 IC 判断；
  - 月末取截面 → ffill 到日频 → 月末行恢复当月值。

运行：
  python factor_build_技术.py
  python factor_build_技术.py --limit-days 20 / --limit-months 3 / --exclude-bj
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

FCT_COLS = ['fct_alpha3', 'fct_alpha13', 'fct_alpha15', 'fct_alpha16',
            'fct_alpha44', 'fct_alpha50', 'fct_alpha55']


def month_end_dates(index):
    dates = pd.Index(index.get_level_values('trade_date').unique()).sort_values()
    return pd.Series(dates, index=dates).groupby(dates.to_period('M')).max().to_numpy()


def rank(df):
    return df.rank(axis=1, pct=True)


def roll_cov(x, y, d):
    mx = x.rolling(d, min_periods=d).mean()
    my = y.rolling(d, min_periods=d).mean()
    return (x * y).rolling(d, min_periods=d).mean() - mx * my


def roll_corr(x, y, d):
    mx = x.rolling(d, min_periods=d).mean()
    my = y.rolling(d, min_periods=d).mean()
    mxy = (x * y).rolling(d, min_periods=d).mean()
    cov = mxy - mx * my
    vx = (x * x).rolling(d, min_periods=d).mean() - mx * mx
    vy = (y * y).rolling(d, min_periods=d).mean() - my * my
    den = np.sqrt(vx * vy)
    return cov / den.where(den != 0)


def ts_min(x, d):
    return x.rolling(d, min_periods=d).min()


def ts_max(x, d):
    return x.rolling(d, min_periods=d).max()


def ts_sum(x, d):
    return x.rolling(d, min_periods=d).sum()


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
    warm_start = (start_ts - pd.DateOffset(years=1)).strftime('%Y-%m-%d')
    log(f'Step 1 读取日频面板（含 {warm_start} 起 1 年预热） ...')
    p = dl.load_price_panel(start=warm_start, end=args.end,
                            cols=['open', 'high', 'low', 'close', 'adj_factor', 'vol', 'amount'],
                            exclude_bj=args.exclude_bj, verbose=True)
    p = p.reset_index().sort_values(['ts_code', 'trade_date']).set_index(['trade_date', 'ts_code'])
    mends = month_end_dates(p.index)
    log(f'市场月末: {len(mends)} 个')

    log('Step 2 构建宽表 ...')
    adj = p['adj_factor']
    O = (p['open'] * adj).unstack('ts_code').sort_index()
    H = (p['high'] * adj).unstack('ts_code').sort_index()
    L = (p['low'] * adj).unstack('ts_code').sort_index()
    C = (p['close'] * adj).unstack('ts_code').sort_index()
    V = p['vol'].unstack('ts_code').sort_index()
    W = (p['amount'] * 10.0 / p['vol'].where(p['vol'] != 0) * adj).unstack('ts_code').sort_index()
    log(f'宽表: {O.shape[0]} 日 × {O.shape[1]} 股')

    log('Step 3 计算 7 个 Alpha ...')
    alphas = {}
    alphas['fct_alpha3'] = -1.0 * roll_corr(rank(O), rank(V), 10)
    log('  Alpha3 完成')
    alphas['fct_alpha13'] = -1.0 * rank(roll_cov(rank(C), rank(V), 5))
    log('  Alpha13 完成')
    alphas['fct_alpha15'] = -1.0 * ts_sum(rank(roll_corr(rank(H), rank(V), 3)), 3)
    log('  Alpha15 完成')
    alphas['fct_alpha16'] = -1.0 * rank(roll_cov(rank(H), rank(V), 5))
    log('  Alpha16 完成')
    alphas['fct_alpha44'] = -1.0 * roll_corr(H, rank(V), 5)
    log('  Alpha44 完成')
    alphas['fct_alpha50'] = -1.0 * ts_max(rank(roll_corr(rank(V), rank(W), 5)), 5)
    log('  Alpha50 完成')
    lo12 = ts_min(L, 12)
    den = ts_max(H, 12) - lo12
    pos = (C - lo12) / den.where(den != 0)
    alphas['fct_alpha55'] = -1.0 * roll_corr(rank(pos), rank(V), 6)
    log('  Alpha55 完成')

    for k in list(alphas):
        alphas[k] = alphas[k].replace([np.inf, -np.inf], np.nan)

    log('Step 4 月末取值 ...')
    series = {}
    for name, wide in alphas.items():
        s = wide.reindex(mends).stack()
        s.index.names = ['trade_date', 'ts_code']
        series[name] = s
    monthly = pd.DataFrame(series).sort_index()[FCT_COLS].dropna(how='all')
    log(f'月末面板（含预热）: {len(monthly):,} 行 × {monthly.shape[1]} 列')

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

    log('Step 5 月频 -> 日频 ffill ...')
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
