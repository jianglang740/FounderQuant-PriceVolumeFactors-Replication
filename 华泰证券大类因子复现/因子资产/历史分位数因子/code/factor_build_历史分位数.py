# -*- coding: utf-8 -*-
"""
华泰「历史分位数大类」因子构建
==============================
依据：华泰证券《华泰单因子测试之历史分位数因子——华泰多因子系列之十三》（2019-10-15）。

本阶段复现估值类历史分位数因子（财报质量类属规范 C 层，暂不复现）：
    ts_rank(EP, n)、ts_rank(BP, n)、ts_rank(SP, n)、ts_rank(DP, n)
    n = 2, 4, 8, 12 个季度（按 63×n 个交易日近似），共 16 列。

定义：
    ts_rank(F, n)_t = F_t 在过去 W=63×n 个交易日中的分位数
                      = #{d in window: F_d <= F_t} / W
    要求窗口完整（W 个交易日全部非空），否则为空；
    与研报一致，分位数越高表示当前估值/股息相对自身历史越"极端"。

口径：
  - EP=1/pe_ttm、BP=1/pb、SP=1/ps_ttm、DP=dv_ttm；分母 0/缺失 -> 空，负值保留；
  - 只用个股自身历史，不跨股票；窗口按个股自身交易日推进；
  - 月末取截面 → ffill 到日频 → 月末行恢复当月值。

运行：
  python factor_build_历史分位数.py
  python factor_build_历史分位数.py --limit-days 20 / --limit-months 3 / --exclude-bj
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

QUARTERS = [(2, 126), (4, 252), (8, 504), (12, 756)]
BASES = ['ep', 'bp', 'sp', 'dp']
FCT_COLS = [f'fct_ts_rank_{b}_{n}q' for b in BASES for n, _ in QUARTERS]


def month_end_dates(index):
    dates = pd.Index(index.get_level_values('trade_date').unique()).sort_values()
    return pd.Series(dates, index=dates).groupby(dates.to_period('M')).max().to_numpy()


def base_wide(p):
    out = {}
    for src, dst in (('pe_ttm', 'ep'), ('pb', 'bp'), ('ps_ttm', 'sp')):
        s = p[src].astype(float)
        s = s.where(s != 0)
        out[dst] = (1.0 / s).unstack('ts_code').sort_index()
    out['dp'] = p['dv_ttm'].astype(float).unstack('ts_code').sort_index()
    return out


def ts_rank_at(wide, mends, W):
    """每个月末取过去 W 日窗口，算当前值的分位数。

    估值字段（尤其 dv_ttm）在部分交易日为空；研报的 ts_rank 允许用可得历史数据。
    本实现要求窗口内至少 60% 的交易日有值，分母用实际有效天数，避免因个别空值
    把整只股票剔除。
    """
    idx = wide.index
    min_obs = max(21, int(W * 0.6))
    out = {}
    for d in mends:
        pos = idx.get_loc(d)
        if pos < W - 1:
            continue
        win = wide.iloc[pos - W + 1:pos + 1]
        cur = wide.iloc[pos]
        valid_count = win.notna().sum(axis=0)
        ok = (valid_count >= min_obs) & cur.notna()
        if not ok.any():
            continue
        cnt = (win <= cur).sum(axis=0)
        pct = cnt / valid_count.where(valid_count > 0)
        pct = pct.where(ok)
        out[d] = pct
    if not out:
        return pd.Series(dtype=float)
    s = pd.concat(out, names=['trade_date', 'ts_code'])
    return s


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
    warm_start = (start_ts - pd.DateOffset(years=4)).strftime('%Y-%m-%d')
    log(f'Step 1 读取日频估值面板（含 {warm_start} 起 4 年预热） ...')
    p = dl.load_price_panel(start=warm_start, end=args.end,
                            cols=['pe_ttm', 'pb', 'ps_ttm', 'dv_ttm'],
                            exclude_bj=args.exclude_bj, verbose=True)

    log('Step 2 构造日频基础因子宽表 ...')
    wide = base_wide(p)
    log(f'宽表: {wide["ep"].shape[0]} 日 × {wide["ep"].shape[1]} 股')

    mends_all = month_end_dates(p.index)
    mends_out = mends_all[mends_all >= np.datetime64(start_ts)]
    log(f'输出月末: {len(mends_out)} 个 ({pd.Timestamp(mends_out[0]).date()} ~ {pd.Timestamp(mends_out[-1]).date()})')

    log('Step 3 计算 16 个 ts_rank ...')
    parts = {}
    for b in BASES:
        for n, W in QUARTERS:
            col = f'fct_ts_rank_{b}_{n}q'
            parts[col] = ts_rank_at(wide[b], mends_out, W)
            log(f'  {col} 完成')

    monthly = pd.DataFrame(parts).sort_index()[FCT_COLS].dropna(how='all')
    log(f'月末面板: {len(monthly):,} 行 × {monthly.shape[1]} 列')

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
        mends_s = pd.Series(dates, index=dates).groupby(dates.to_period('M')).max().to_numpy()
        if len(mends_s) > args.limit_months:
            cutoff = mends_s[args.limit_months - 1]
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
