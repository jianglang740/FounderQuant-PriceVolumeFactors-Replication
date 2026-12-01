# -*- coding: utf-8 -*-
"""
勇攀高峰因子 —— 分钟频数据获取
==============================
文件名由项目规范第九条统一规定（`pull_minute_amount.py`）：凡复现需要分钟频数据，
一律由本脚本提供。

唯一数据源: <仓库根目录>/行情数据/minute/1min/year=YYYY/month=MM.parquet
            (trade_date, ts_code, trade_time, open, high, low, close, vol, amount, adj_factor)

分钟板块口径 (源文件每只股票-日 241 根 bar，北交所部分月份 271 根):
  09:30            首根 1 分钟线 —— 本因子保留 (见下)
  09:31..11:30     连续竞价 —— 保留
  13:01..15:00     连续竞价 + 收盘集合竞价 —— 保留
  15:01..15:30     北交所盘后固定价格交易 —— 剔除 (仅 920xxx.BJ 有, 部分月份 271 根)

为什么本因子保留 09:30 这一根（与花隐林间等只用 09:31..15:00 的因子不同）：
  研报第 3.2 节明言“计算全天 233 分钟的协方差”，而“更优波动率”要回看 t−4..t 共 5 分钟。
  本数据日内共 241 根 bar（09:30~11:30 共 121 根、13:01~15:00 共 120 根）：
      上午 121 − 4(预热) = 117，下午 120 − 4(预热) = 116，合计 117 + 116 = 233。
  若剔除 09:30（剩下 240 根）则只有 232 根，与研报的 233 差一根。故本因子以 241 根为准，
  且 5 分钟窗口不跨午休（实测数据里 09:30 这根是真实的 1 分钟 bar，O=H=L=C 仅占 49.7%，
  不是集合竞价单一价格）。

分钟价未复权，但“更优波动率”= 同一窗口内 20 个价格的标准差/均值之平方，是**无量纲的比**，
复权因子在同一交易日内恒定，故无需换算（规范第十条“日内部分用不复权价”）。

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

# 本因子的分钟板块: 09:30 ~ 15:00 (241 根), 剔除北交所盘后固定价格交易
SESSION_FIRST = '09:30'
SESSION_LAST = '15:00'
_FIRST_MIN = 9 * 60 + 30
_LAST_MIN = 15 * 60

MINUTE_COLS = ['trade_date', 'ts_code', 'trade_time', 'open', 'high', 'low', 'close', 'vol']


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


def load_minute_month(year, month, cols=None, first_min=_FIRST_MIN, last_min=_LAST_MIN):
    """读取单月分钟数据, 只保留 [first_min, last_min] 分钟数区间, 按 (交易日, 股票, 时间) 排序。

    first_min / last_min 以“当天第几分钟”(hour*60+minute) 表示, 默认 570(09:30) ~ 900(15:00)。
    返回 DataFrame, 列为 MINUTE_COLS (或其子集)。
    """
    df = pd.read_parquet(_month_path(year, month),
                         columns=list(cols) if cols else MINUTE_COLS)

    hm = df['trade_time'].dt.hour * 60 + df['trade_time'].dt.minute   # 分钟数, 避免 strftime
    df = df[(hm >= first_min) & (hm <= last_min)]
    # 按 (交易日, 股票, 时间) 排序: 每个交易日连续成块, 块内每只股票连续成段
    df = df.sort_values(['trade_date', 'ts_code', 'trade_time'],
                        kind='mergesort').reset_index(drop=True)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--list', action='store_true', help='列出可用月份文件')
    ap.add_argument('--year', type=int)
    ap.add_argument('--month', type=int)
    ap.add_argument('--first-min', type=int, default=_FIRST_MIN,
                    help='分钟数下界, 默认 570=09:30; 传 571 即 09:31')
    args = ap.parse_args()

    if args.list:
        months = list(iter_minute_months())
        print(f'{len(months)} 个月文件: '
              f'{months[0][0]}-{months[0][1]:02d} ~ {months[-1][0]}-{months[-1][1]:02d}')
        return

    if not (args.year and args.month):
        ap.error('需要 --year 与 --month（或用 --list）')
    df = load_minute_month(args.year, args.month, first_min=args.first_min)
    key = ['trade_date', 'ts_code']
    n_bar = df.groupby(key, sort=False).size()
    print(f'{args.year}-{args.month:02d}: {len(df):,} 行, '
          f'{df["trade_date"].nunique()} 个交易日, {df["ts_code"].nunique():,} 只股票')
    print(f'每股票-日 bar 数: min={n_bar.min()} max={n_bar.max()} '
          f'中位={int(n_bar.median())}（应为 241）')
    print(df.head(3).to_string(index=False))


if __name__ == '__main__':
    main()
