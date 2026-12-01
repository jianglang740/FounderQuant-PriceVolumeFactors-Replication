# -*- coding: utf-8 -*-
"""
华泰大类因子 —— 日频取数入口
============================
唯一数据源：仓库根目录 行情数据/daily/
提供 load_price_panel()，索引 (trade_date, ts_code)，并算出 close_adj。

样本区间由《华泰证券大类因子复现规范.txt》第二节规定：
默认 2016-01-01 ~ 2026-01-01；可由构建脚本的 --start/--end 覆盖。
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


BASE = _find_repo_root(_HERE)              # 仓库根目录
DAILY_DIR = os.path.join(BASE, '行情数据', 'daily')

START = '2016-01-01'
END = '2026-01-01'

_RAW_COLS = ['trade_date', 'ts_code', 'close', 'adj_factor',
             'pe_ttm', 'pb', 'ps_ttm', 'dv_ttm',
             'is_st', 'listed_days']

PANEL_COLS = ['close_adj', 'pe_ttm', 'pb', 'ps_ttm', 'dv_ttm',
              'is_st', 'listed_days']


def load_price_panel(start=START, end=END, cols=None, exclude_bj=False, verbose=True):
    """读取日频面板，索引 (trade_date, ts_code)，并就地计算 close_adj。

    cols: 在 PANEL_COLS 之内选择；默认全部。
    exclude_bj: 剔除北交所（.BJ）；默认保留。
    """
    table = ds.dataset(DAILY_DIR, format='parquet')
    flt = ((pc.field('trade_date') >= pd.Timestamp(start).to_pydatetime()) &
           (pc.field('trade_date') < pd.Timestamp(end).to_pydatetime()))
    df = table.to_table(columns=_RAW_COLS, filter=flt).to_pandas()

    df['close_adj'] = df['close'] * df['adj_factor']
    if exclude_bj:
        df = df[~df['ts_code'].str.endswith('.BJ')]

    keep = list(cols) if cols else list(PANEL_COLS)
    df = df.set_index(['trade_date', 'ts_code']).sort_index()[keep]

    if verbose:
        print(f'日频面板: {df.shape[0]:,} 行 × {df.shape[1]} 列 '
              f'({df.index.get_level_values("trade_date").min().date()} ~ '
              f'{df.index.get_level_values("trade_date").max().date()})')
    return df
