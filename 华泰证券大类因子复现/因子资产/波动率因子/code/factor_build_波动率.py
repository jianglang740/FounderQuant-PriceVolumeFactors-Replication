# -*- coding: utf-8 -*-
"""
华泰「波动率大类」因子构建
==========================
依据：华泰证券《华泰单因子测试之波动率类因子——华泰多因子系列之六》（2017-03-27）。

本阶段按研报重点展示的窗口实施 15 列：
    std_1m/3m/4m/5m/6m                 日收益率序列标准差
    high_r_std_4m / low_r_std_4m       日内最大涨幅/最大跌幅序列标准差
    hml_r_std_5m / hpl_r_std_5m        high/low 标准差之差/之和
    id1_std_3m                          对市场收益一元回归的残差标准差（proxy）
    id2_std_3m / up / down / umd / upd  对市场+规模+BP 三元回归的残差统计（proxy）

代理口径：
  市场收益 = 全 A 流通市值加权日收益；
  规模因子收益 = ln(circ_mv) 每日 top/bottom 20% 等权多空收益；
  BP 因子收益 = 1/pb 每日 top/bottom 20% 等权多空收益。
研报使用中证全指与结构化风险模型的规模/BP 因子收益；本实现为可复现的代理，列名与文档标注 proxy。

运行：
  python factor_build_波动率.py
  python factor_build_波动率.py --limit-days 20 / --limit-months 3 / --exclude-bj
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

STD_HORIZONS = [('1m', 21), ('3m', 63), ('4m', 84), ('5m', 105), ('6m', 126)]
FCT_COLS = ([f'fct_std_{l}' for l, _ in STD_HORIZONS]
            + ['fct_high_r_std_4m', 'fct_low_r_std_4m',
               'fct_hml_r_std_5m', 'fct_hpl_r_std_5m',
               'fct_id1_std_3m', 'fct_id2_std_3m',
               'fct_id2_std_up_3m', 'fct_id2_std_down_3m',
               'fct_id2_std_umd_3m', 'fct_id2_std_upd_3m'])


def month_end_dates(index):
    dates = pd.Index(index.get_level_values('trade_date').unique()).sort_values()
    return pd.Series(dates, index=dates).groupby(dates.to_period('M')).max().to_numpy()


def roll_std(s, w):
    return s.groupby(level='ts_code', sort=False).transform(
        lambda x: x.rolling(w, min_periods=w).std())


def daily_factor_returns(p):
    """市场、规模、BP 的日收益代理。返回 (F, ret_wide)。"""
    ret = p.groupby(level='ts_code', sort=False)['close_adj'].pct_change(fill_method=None)
    retw = ret.unstack('ts_code').sort_index()
    mvw = p['circ_mv'].unstack('ts_code').sort_index().reindex(retw.index)
    pbw = p['pb'].unstack('ts_code').sort_index().reindex(retw.index)

    mkt = (retw * mvw).sum(axis=1, skipna=True) / mvw.where(retw.notna()).sum(axis=1, skipna=True)

    def ls_factor(x):
        r = x.rank(axis=1, pct=True)
        top = r >= 0.8
        bot = r <= 0.2
        return retw.where(top).mean(axis=1, skipna=True) - retw.where(bot).mean(axis=1, skipna=True)

    lnmv = np.log(mvw.where(mvw > 0))
    bp = 1.0 / pbw.where(pbw != 0)
    F = pd.DataFrame({'mkt': mkt, 'size': ls_factor(lnmv), 'bp': ls_factor(bp)}).dropna()
    return F, retw.reindex(F.index)


def id_stats(p, F, retw, mends, Nd=63):
    """每个月末取最近 Nd 日，对市场（id1）与市场+规模+BP（id2）回归，算残差统计。"""
    out1, out2 = {}, {}
    idx = F.index
    for d in mends:
        if d not in idx:
            continue
        pos = idx.get_loc(d)
        if pos < Nd - 1:
            continue
        X = np.column_stack([np.ones(Nd), F.iloc[pos - Nd + 1:pos + 1].to_numpy()])
        Y = retw.iloc[pos - Nd + 1:pos + 1]
        valid = Y.notna().all(axis=0)
        if not valid.any():
            continue
        codes = Y.columns[valid]
        Yv = Y.loc[:, valid].to_numpy()

        b1, *_ = np.linalg.lstsq(X[:, :2], Yv, rcond=None)
        r1 = Yv - X[:, :2] @ b1
        s1 = r1.std(axis=0, ddof=1)

        b2, *_ = np.linalg.lstsq(X, Yv, rcond=None)
        r2 = Yv - X @ b2
        s2 = r2.std(axis=0, ddof=1)
        pos_m = r2 > 0
        neg_m = r2 < 0
        up = np.array([r2[pos_m[:, j], j].std(ddof=1) if pos_m[:, j].sum() > 1 else np.nan
                       for j in range(r2.shape[1])])
        down = np.array([r2[neg_m[:, j], j].std(ddof=1) if neg_m[:, j].sum() > 1 else np.nan
                         for j in range(r2.shape[1])])

        out1[d] = pd.Series(s1, index=codes, name='fct_id1_std_3m')
        out2[d] = pd.DataFrame({'fct_id2_std_3m': s2,
                                'fct_id2_std_up_3m': up,
                                'fct_id2_std_down_3m': down,
                                'fct_id2_std_umd_3m': up - down,
                                'fct_id2_std_upd_3m': up + down}, index=codes)
    s1 = pd.concat(out1, names=['trade_date', 'ts_code']) if out1 else pd.Series(dtype=float)
    if out2:
        s2 = pd.concat(out2, names=['trade_date', 'ts_code'])
        return s1, {c: s2[c] for c in s2.columns}
    return s1, {}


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
                            cols=['close_adj', 'high', 'low', 'pre_close', 'pb', 'circ_mv'],
                            exclude_bj=args.exclude_bj, verbose=True)
    p = p.reset_index().sort_values(['ts_code', 'trade_date']).set_index(['trade_date', 'ts_code'])

    mends = month_end_dates(p.index)
    mend_mask = p.index.get_level_values('trade_date').isin(set(mends))
    log(f'市场月末: {len(mends)} 个 ({pd.Timestamp(mends[0]).date()} ~ {pd.Timestamp(mends[-1]).date()})')

    log('Step 2 日频波动率因子 ...')
    r = p.groupby(level='ts_code', sort=False)['close_adj'].pct_change(fill_method=None)
    high_r = p['high'] / p['pre_close'].where(p['pre_close'] != 0) - 1.0
    low_r = p['low'] / p['pre_close'].where(p['pre_close'] != 0) - 1.0

    parts = {}
    for label, Nd in STD_HORIZONS:
        parts[f'fct_std_{label}'] = roll_std(r, Nd)[mend_mask]
        log(f'  std_{label} 完成')
    hr4 = roll_std(high_r, 84)
    lr4 = roll_std(low_r, 84)
    hr5 = roll_std(high_r, 105)
    lr5 = roll_std(low_r, 105)
    parts['fct_high_r_std_4m'] = hr4[mend_mask]
    parts['fct_low_r_std_4m'] = lr4[mend_mask]
    parts['fct_hml_r_std_5m'] = (hr5 - lr5)[mend_mask]
    parts['fct_hpl_r_std_5m'] = (hr5 + lr5)[mend_mask]
    log('  high/low/hml/hpl 完成')

    log('Step 3 id1/id2（市场/规模/BP 代理） ...')
    F, retw = daily_factor_returns(p)
    log(f'  日频因子收益序列: {len(F)} 行')
    id1, id2 = id_stats(p, F, retw, mends, 63)
    if len(id1):
        parts['fct_id1_std_3m'] = id1
    for c, s in id2.items():
        parts[c] = s
    log('  id1/id2 完成')

    monthly = pd.DataFrame(parts).sort_index()
    monthly = monthly[[c for c in FCT_COLS if c in monthly.columns]].dropna(how='all')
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
