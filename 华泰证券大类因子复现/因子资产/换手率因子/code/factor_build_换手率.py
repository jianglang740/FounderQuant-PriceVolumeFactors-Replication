# -*- coding: utf-8 -*-
"""
华泰「换手率大类」因子构建
==========================
依据：华泰证券《华泰单因子测试之换手率类因子——华泰多因子系列之五》（2017-01-09）。

子因子（N=1,3,6 个月，月按 21/63/126 个交易日近似）：
    turn_Nm            最近 N 个月日均换手率
    bias_turn_Nm       turn_Nm / turn_24m - 1
    std_turn_Nm        最近 N 个月日换手率序列的样本标准差（ddof=1）
    bias_std_turn_Nm   std_turn_Nm / std_turn_24m - 1

口径：
  - 默认换手率 turnover_rate_f（自由流通口径）；--turn total 改用 turnover_rate；
  - 24m 窗口 = 504 个交易日，要求完整窗口，不降级 min_periods；
  - 滚动窗口按个股自身交易日推进，停牌日不占窗口；
  - 月末取截面 → ffill 到日频 → 月末行恢复当月值。

运行：
  python factor_build_换手率.py
  python factor_build_换手率.py --turn total
  python factor_build_换手率.py --limit-days 20 / --limit-months 3 / --exclude-bj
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

HORIZONS = [('1m', 21), ('3m', 63), ('6m', 126)]
FCT_COLS = ([f'fct_turn_{l}' for l, _ in HORIZONS]
            + [f'fct_bias_turn_{l}' for l, _ in HORIZONS]
            + [f'fct_std_turn_{l}' for l, _ in HORIZONS]
            + [f'fct_bias_std_turn_{l}' for l, _ in HORIZONS])


def month_end_dates(index):
    dates = pd.Index(index.get_level_values('trade_date').unique()).sort_values()
    return pd.Series(dates, index=dates).groupby(dates.to_period('M')).max().to_numpy()


def roll_mean(s, w):
    return s.groupby(level='ts_code', sort=False).transform(
        lambda x: x.rolling(w, min_periods=w).mean())


def roll_std(s, w):
    return s.groupby(level='ts_code', sort=False).transform(
        lambda x: x.rolling(w, min_periods=w).std())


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
    ap.add_argument('--turn', choices=['f', 'total'], default='f',
                    help='换手率口径: f=自由流通 turnover_rate_f, total=总股本 turnover_rate')
    args = ap.parse_args()

    start_ts = pd.Timestamp(args.start)
    warm_start = (start_ts - pd.DateOffset(years=2)).strftime('%Y-%m-%d')
    log(f'Step 1 读取日频面板（含 {warm_start} 起 2 年预热） ...')
    p = dl.load_price_panel(start=warm_start, end=args.end,
                            cols=['turnover_rate', 'turnover_rate_f'],
                            exclude_bj=args.exclude_bj, verbose=True)
    p = p.reset_index().sort_values(['ts_code', 'trade_date']).set_index(['trade_date', 'ts_code'])
    col = 'turnover_rate_f' if args.turn == 'f' else 'turnover_rate'
    tr = p[col].astype(float)

    mends = month_end_dates(p.index)
    mend_mask = p.index.get_level_values('trade_date').isin(set(mends))
    log(f'市场月末: {len(mends)} 个 ({pd.Timestamp(mends[0]).date()} ~ {pd.Timestamp(mends[-1]).date()})')

    log(f'Step 2 日频换手率因子（口径 {col}） ...')
    mean24 = roll_mean(tr, 504)
    std24 = roll_std(tr, 504)
    parts = {}
    for label, Nd in HORIZONS:
        meanN = roll_mean(tr, Nd)
        stdN = roll_std(tr, Nd)
        parts[f'fct_turn_{label}'] = meanN[mend_mask]
        parts[f'fct_std_turn_{label}'] = stdN[mend_mask]
        parts[f'fct_bias_turn_{label}'] = (meanN / mean24.where(mean24 > 0) - 1)[mend_mask]
        parts[f'fct_bias_std_turn_{label}'] = (stdN / std24.where(std24 > 0) - 1)[mend_mask]
        log(f'  {label}: turn/std/bias/bias_std 完成')

    monthly = pd.DataFrame(parts).sort_index()[FCT_COLS].dropna(how='all')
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

    log('Step 3 月频 -> 日频 ffill ...')
    fct_full = to_daily_and_ffill(monthly_out, panel_out.index, month_end_dates(panel_out.index), FCT_COLS)

    tags = []
    if args.limit_days:
        tags.append(f'smoke_{args.limit_days}d')
    if args.limit_months:
        tags.append(f'smoke_{args.limit_months}m')
    if args.exclude_bj:
        tags.append('exclude_bj')
    if args.turn != 'f':
        tags.append(f'turn_{args.turn}')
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
