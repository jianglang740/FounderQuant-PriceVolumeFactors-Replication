# -*- coding: utf-8 -*-
"""
行情面板加载器 —— 数据源: <仓库根目录>/行情数据/daily/
====================================================
读 `行情数据/daily/year=YYYY.parquet` (Tushare 口径), 整理成因子构建脚本与
回测框架共用的日频面板, 索引 (trade_date, ts_code), 列名与源数据保持一致。

源数据是未复权价 + 逐行 `adj_factor`, 面板里把复权价直接算好:
    open_adj  = open  × adj_factor
    high_adj  = high  × adj_factor
    low_adj   = low   × adj_factor
    close_adj = close × adj_factor

样本区间由 仓库根目录《复现所用样本之时间范围及相关规范.txt》第一条 规定:
2021-01-01 ~ 2026-01-01。
"""

import os

import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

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

START = '2021-01-01'    # 含
END = '2026-01-01'      # 不含

_RAW_COLS = [
    'trade_date', 'ts_code', 'open', 'high', 'low', 'close',
    'vol', 'amount', 'pct_chg', 'turnover_rate',
    'adj_factor', 'is_st', 'listed_days',
]

PANEL_COLS = [
    'open', 'high', 'low', 'close', 'vol', 'amount', 'pct_chg', 'turnover_rate',
    'open_adj', 'high_adj', 'low_adj', 'close_adj',
    'is_st', 'listed_days',
]


def load_price_panel(start=START, end=END, cols=None, verbose=True):
    """
    读取并整理日频行情面板。

    start/end: 'YYYY-MM-DD', 左闭右开
    cols: 只保留这些面板列 + 索引 (默认 PANEL_COLS 全给; 因子构建只需几列)
    """
    if not os.path.isdir(DAILY_DIR):
        raise FileNotFoundError(f'找不到日线目录: {DAILY_DIR}')

    if verbose:
        print(f'读取 {DAILY_DIR}  [{start}, {end}) ...', flush=True)

    table = ds.dataset(DAILY_DIR, format='parquet')
    flt = (pc.field('trade_date') >= pd.Timestamp(start).to_pydatetime()) & \
          (pc.field('trade_date') < pd.Timestamp(end).to_pydatetime())
    df = table.to_table(columns=_RAW_COLS, filter=flt).to_pandas()

    # 复权价 = 真实价 × 累计后复权因子
    for src, dst in (('open', 'open_adj'), ('high', 'high_adj'),
                     ('low', 'low_adj'), ('close', 'close_adj')):
        df[dst] = df[src] * df['adj_factor']

    keep = list(cols) if cols else list(PANEL_COLS)
    df = df.set_index(['trade_date', 'ts_code']).sort_index()[keep]

    if verbose:
        d = df.index.get_level_values('trade_date')
        print(f'  面板: {df.shape[0]:,} 行, {df.index.get_level_values("ts_code").nunique():,} 只, '
              f'{d.nunique():,} 个交易日 ({d.min().date()} ~ {d.max().date()})', flush=True)

    return df
