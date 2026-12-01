# -*- coding: utf-8 -*-
"""
华泰「估值大类」因子构建
========================
依据：华泰证券《华泰单因子测试之估值类因子——华泰多因子系列之二》（2016-09-29）。

本阶段只复现日线估值字段可支撑的 4 个因子：
    EP = 1 / pe_ttm      （净利润 TTM / 总市值）
    BP = 1 / pb          （净资产 / 总市值）
    SP = 1 / ps_ttm      （营业收入 TTM / 总市值）
    DP = dv_ttm          （近 12 个月现金红利 / 总市值，单位 %）
EPcut / NCFP / OCFP / FCFP / EV2EBITDA / PEG 需要财报字段，列入规范 C 层，不在此实现。

口径：
  - 分母为 0 或缺失 -> 当日为空；分母为负 -> 保留负值（亏损、负净资产），不截断；
  - 日频计算，只在每个自然月最后一个交易日取截面；
  - 月频值写入月末行后，按个股 ffill 到日频；月末行本身恢复为当月计算值
    （缺失保持缺失，不拿上月旧值冒充当月值，避免 stale 值进入月末截面）；
  - 无前视：T 日值只用 T 日收盘已知的估值字段。

运行：
  python factor_build_估值.py
  python factor_build_估值.py --limit-days 20
  python factor_build_估值.py --limit-months 3
  python factor_build_估值.py --exclude-bj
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

FCT_COLS = ['fct_ep', 'fct_bp', 'fct_sp', 'fct_dp']


def month_end_dates(index):
    dates = pd.Index(index.get_level_values('trade_date').unique()).sort_values()
    return pd.Series(dates, index=dates).groupby(dates.to_period('M')).max().to_numpy()


def build_raw(panel):
    """日频原始因子：估值字段 -> 因子值。"""
    f = pd.DataFrame(index=panel.index)
    for src, dst in (('pe_ttm', 'fct_ep'), ('pb', 'fct_bp'), ('ps_ttm', 'fct_sp')):
        s = panel[src].astype(float)
        s = s.where(s != 0)          # 0 与 NaN 都留空；负值保留
        f[dst] = 1.0 / s
    f['fct_dp'] = panel['dv_ttm'].astype(float)
    return f


def build_monthly(f, mends):
    """只在市场月末取截面；整行全空的股票-月丢弃。"""
    is_mend = f.index.get_level_values('trade_date').isin(set(mends))
    m = f[is_mend].dropna(how='all')
    return m


def to_daily_and_ffill(fct_monthly, panel_index, mends):
    """月频 -> 日频：ffill 到日频，但每个月末行恢复为当月值（缺失保持缺失）。"""
    out = fct_monthly.reindex(panel_index).groupby(level='ts_code', sort=False).ffill()
    out = out.reindex(panel_index)
    for d in mends:
        day_mask = out.index.get_level_values('trade_date') == d
        if not day_mask.any():
            continue
        idx_day = out.index[day_mask]
        block = fct_monthly.reindex(idx_day)[FCT_COLS]
        out.loc[idx_day, FCT_COLS] = block.to_numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--start', default=dl.START)
    ap.add_argument('--end', default=dl.END)
    ap.add_argument('--limit-days', type=int, default=None,
                    help='只取前 N 个交易日（冒烟测试，另存）')
    ap.add_argument('--limit-months', type=int, default=None,
                    help='只取前 N 个月末截面（冒烟测试，另存）')
    ap.add_argument('--exclude-bj', action='store_true')
    args = ap.parse_args()

    log('Step 1 读取日频估值面板 ...')
    panel = dl.load_price_panel(start=args.start, end=args.end,
                                cols=['pe_ttm', 'pb', 'ps_ttm', 'dv_ttm'],
                                exclude_bj=args.exclude_bj, verbose=True)

    if args.limit_days:
        dates = pd.Index(panel.index.get_level_values('trade_date').unique()).sort_values()
        keep = set(dates[:args.limit_days])
        panel = panel[panel.index.get_level_values('trade_date').isin(keep)]
        log(f'冒烟：只保留前 {args.limit_days} 个交易日，剩 {len(panel):,} 行')

    if args.limit_months:
        dates = pd.Index(panel.index.get_level_values('trade_date').unique()).sort_values()
        mends_all = pd.Series(dates, index=dates).groupby(dates.to_period('M')).max().to_numpy()
        if len(mends_all) > args.limit_months:
            cutoff = mends_all[args.limit_months - 1]
            panel = panel[panel.index.get_level_values('trade_date') <= cutoff]
            log(f'冒烟：只保留前 {args.limit_months} 个月末，截至 {pd.Timestamp(cutoff).date()}')

    log('Step 2 计算日频原始因子 ...')
    raw = build_raw(panel)
    log('日频原始列非空占比：\n' + raw[FCT_COLS].notna().mean().round(4).to_string())

    log('Step 3 取市场月末截面 ...')
    mends = month_end_dates(panel.index)
    monthly = build_monthly(raw, mends)
    log(f'月末面板: {len(monthly):,} 行 × {monthly.shape[1]} 列，{len(mends)} 个月末')

    log('Step 4 月频 -> 日频 ffill（月末行恢复当月值） ...')
    fct_full = to_daily_and_ffill(monthly, panel.index, mends)[FCT_COLS]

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
    if len(monthly):
        last = monthly.index.get_level_values('trade_date').max()
        print(f'\n=== 最后一个月末({pd.Timestamp(last).date()}) 截面 ===')
        print(monthly.xs(last, level='trade_date')[FCT_COLS]
              .describe().loc[['mean', 'std', 'count']].T.round(6).to_string())


if __name__ == '__main__':
    main()
