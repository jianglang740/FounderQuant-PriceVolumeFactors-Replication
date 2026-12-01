# -*- coding: utf-8 -*-
"""
花隐林间因子 —— 分钟频数据获取
==============================
文件名由项目规范第九条统一规定（`pull_minute_amount.py`）：凡复现需要分钟频数据，
一律由本脚本提供。

唯一数据源: <仓库根目录>/行情数据/minute/1min/year=YYYY/month=MM.parquet
            (trade_date, ts_code, trade_time, open, high, low, close, vol, amount, adj_factor)

分钟板块口径 (源文件每只股票-日 241 根 bar):
  09:30            开盘集合竞价 —— 剔除 (单一价格撮合, 与逐分钟连续竞价不同源)
  09:31..15:00     连续竞价 + 收盘集合竞价 —— 保留, 共 240 根
  15:01..15:30     北交所盘后固定价格交易 —— 剔除 (仅 920xxx.BJ 有, 部分月份 271 根)
理由见《方正金工量价因子复现之待著而救因子.md》§4.2。

本因子的逐日 OLS 用到 `close`（分钟收盘价：分钟收益率 r_t = C_t/C_{t-1} − 1）与
`vol`（分钟成交量：增量成交量 ΔV_t = V_t − V_{t-1}）；调用时传
cols=['trade_date','ts_code','trade_time','close','vol'] 即可。
分钟价未复权，但回归只用到同一交易日内的收盘价比值，复权因子在日内为常数，故无需换算。

样本区间复用 data_loader.START/END（即项目规范第一条 2021-01-01 ~ 2026-01-01）。

用法:
  python pull_minute_amount.py --list                    # 列出可用月份文件
  python pull_minute_amount.py --year 2021 --month 1     # 检查单月: 行数/股票数/bar 数
"""

import argparse
import os
import sys

import pandas as pd

# 显式把本目录加入 sys.path: 用 `python -I` 运行时不会自动加脚本目录, 同目录 import 会失败
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from data_loader import START, END, BASE  # noqa: E402

MINUTE_DIR = os.path.join(BASE, '行情数据', 'minute', '1min')

# 连续竞价时段: 剔除 09:30 开盘集合竞价, 剔除 15:01 之后的盘后固定价格交易
SESSION_FIRST = '09:31'
SESSION_LAST = '15:00'
_FIRST_MIN = 9 * 60 + 31
_LAST_MIN = 15 * 60

MINUTE_COLS = ['trade_date', 'ts_code', 'trade_time', 'close', 'vol']


def _month_path(year, month):
    return os.path.join(MINUTE_DIR, f'year={year}', f'month={month:02d}.parquet')


def iter_minute_months(start=START, end=END):
    """按 (年, 月) 顺序产出 (year, month, path)，只覆盖 [start, end) 触及的月份。"""
    t0, t1 = pd.Timestamp(start), pd.Timestamp(end)
    for y in range(t0.year, t1.year + 1):
        for m in range(1, 13):
            if (y, m) < (t0.year, t0.month) or (y, m) > (t1.year, t1.month):
                continue
            path = _month_path(y, m)
            if os.path.exists(path):
                yield y, m, path


def load_minute_month(year, month, cols=None):
    """读取单月分钟数据, 只保留连续竞价时段(09:31..15:00), 按 (交易日, 股票, 时间) 排序。

    返回 DataFrame, 列为 MINUTE_COLS (或其子集)。
    """
    df = pd.read_parquet(_month_path(year, month),
                         columns=list(cols) if cols else MINUTE_COLS)

    hm = df['trade_time'].dt.hour * 60 + df['trade_time'].dt.minute   # 分钟数, 避免 strftime
    df = df[(hm >= _FIRST_MIN) & (hm <= _LAST_MIN)]
    # 按 (交易日, 股票, 时间) 排序: 每个交易日连续成块, 块内每只股票连续成段
    df = df.sort_values(['trade_date', 'ts_code', 'trade_time'],
                        kind='mergesort').reset_index(drop=True)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--list', action='store_true', help='列出可用月份文件')
    ap.add_argument('--year', type=int)
    ap.add_argument('--month', type=int)
    args = ap.parse_args()

    if args.list:
        months = list(iter_minute_months())
        print(f'{len(months)} 个月文件: '
              f'{months[0][0]}-{months[0][1]:02d} ~ {months[-1][0]}-{months[-1][1]:02d}')
        return

    if not (args.year and args.month):
        ap.error('需要 --year 与 --month（或用 --list）')
    df = load_minute_month(args.year, args.month)
    key = ['trade_date', 'ts_code']
    n_bar = df.groupby(key, sort=False).size()
    print(f'{args.year}-{args.month:02d}: {len(df):,} 行, '
          f'{df["trade_date"].nunique()} 个交易日, {df["ts_code"].nunique():,} 只股票')
    print(f'每股票-日 bar 数: min={n_bar.min()} max={n_bar.max()} '
          f'中位={int(n_bar.median())}（应为 240）')
    print(df.head(3).to_string(index=False))


if __name__ == '__main__':
    main()
