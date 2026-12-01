# -*- coding: utf-8 -*-
"""
飞蛾扑火因子 —— 日频取数入口
============================
唯一数据源: <仓库根目录>/行情数据/  (第三方全 A 行情集)

提供:
  load_price_panel()   日频面板 (open / close / circ_mv / close_adj / is_st / listed_days ...),
                       供因子构建与回测使用
  BASE / START / END   路径与样本区间常量, 供 pull_minute_amount.py 复用

分钟频数据的获取在 pull_minute_amount.py（项目规范第九条：凡复现需要分钟频数据，
一律由该脚本提供），本模块不读分钟表。

样本区间由 仓库根目录《复现所用样本之时间范围及相关规范.txt》第一条 规定:
2021-01-01 ~ 2026-01-01。
"""

import os

import pandas as pd
import pyarrow.dataset as ds
import pyarrow.compute as pc

_HERE = os.path.dirname(os.path.abspath(__file__))
def _find_repo_root(start):
    """向上查找同时包含 行情数据/ 与 通用初步回测框架 的仓库根目录。"""
    p = os.path.abspath(start)
    while True:
        if (os.path.isdir(os.path.join(p, '行情数据'))
                and os.path.isfile(os.path.join(p, '通用初步回测框架（两份面板数据）.py'))):
            return p
        parent = os.path.dirname(p)
        if parent == p:
            raise RuntimeError('找不到仓库根目录（需包含 行情数据/ 与 通用初步回测框架（两份面板数据）.py）')
        p = parent


BASE = _find_repo_root(_HERE)   # 仓库根目录（行情数据/ 与回测框架所在处）
DAILY_DIR = os.path.join(BASE, '行情数据', 'daily')

START = '2021-01-01'
END = '2026-01-01'


# ---------------------------------------------------------------------------
# 日频面板
# ---------------------------------------------------------------------------
_RAW_COLS = ['trade_date', 'ts_code', 'open', 'high', 'low', 'close', 'vol', 'amount',
             'pct_chg', 'turnover_rate', 'circ_mv', 'total_mv', 'adj_factor', 'is_st',
             'listed_days']

PANEL_COLS = ['open', 'high', 'low', 'close', 'vol', 'amount', 'pct_chg', 'turnover_rate',
              'circ_mv', 'total_mv',
              'open_adj', 'high_adj', 'low_adj', 'close_adj', 'is_st', 'listed_days']


def load_price_panel(start=START, end=END, cols=None, verbose=True):
    """读取日频面板, 索引 (trade_date, ts_code), 并就地算出 open_adj/high_adj/low_adj/close_adj。

    cols: 需要保留的列 (在上述 PANEL_COLS 之内); 默认全部。
    """
    table = ds.dataset(DAILY_DIR, format='parquet')
    flt = ((pc.field('trade_date') >= pd.Timestamp(start).to_pydatetime()) &
           (pc.field('trade_date') < pd.Timestamp(end).to_pydatetime()))
    df = table.to_table(columns=_RAW_COLS, filter=flt).to_pandas()

    for src, dst in (('open', 'open_adj'), ('high', 'high_adj'),
                     ('low', 'low_adj'), ('close', 'close_adj')):
        df[dst] = df[src] * df['adj_factor']

    keep = list(cols) if cols else list(PANEL_COLS)
    df = df.set_index(['trade_date', 'ts_code']).sort_index()[keep]
    if verbose:
        print(f'日频面板: {df.shape[0]:,} 行 × {df.shape[1]} 列 '
              f'({df.index.get_level_values("trade_date").min().date()} ~ '
              f'{df.index.get_level_values("trade_date").max().date()})')
    return df
