# -*- coding: utf-8 -*-
"""
球队硬币因子构建脚本
====================
基于方正证券研报《个股动量效应的识别及"球队硬币"因子构建》(曹春晓, 2022-06)
严格按《方正金工量价因子复现之球队硬币因子.md》实现。

数据源: <仓库根目录>/行情数据/daily/  (经 code/data_loader.py 整理)
输出: fct_df.parquet, 索引 (trade_date, ts_code) 与行情面板完全对齐,
      共 13 列(见方案 4.1 节)。

计算流程:
  Step 1  日度基础指标: 日间/日内/隔夜收益率, 换手率变化量
  Step 2  日度截面比较 → 换手翻转(硬币型翻转) 与 隔夜距离/换手距离
  Step 3  按 ts_code 滚动 20 日 → 均值/标准差 → 波动翻转(硬币型翻转)
  Step 4  月底取值 → 等权合成各维度修正因子 → 等权合成球队硬币因子
  Step 5  月度因子"前向填充"到日频(无前视), 与行情面板索引对齐
          每个交易日取最近一个已过去月底的因子值, 可直接用于日频回测
"""

import os
import sys
import numpy as np
import pandas as pd
import time

# ---------------------------------------------------------------------------
# 路径适配 (目录已重组: 脚本在 code/, 产物在根目录)
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)
import data_loader as dl   # noqa: E402  唯一数据源: <仓库根目录>/行情数据/daily/

# ---------------------------------------------------------------------------
# 参数
# ---------------------------------------------------------------------------
WIN = 20          # 滚动窗口: 过去20个交易日
OUT_FILE = os.path.join(BASE, 'fct_df.parquet') #输出 (球队硬币根目录)

FCT_COLS = [
    'fct_interday_raw', 'fct_interday_volflip', 'fct_interday_turnflip', 'fct_interday_modified',
    'fct_intraday_raw', 'fct_intraday_volflip', 'fct_intraday_turnflip', 'fct_intraday_modified',
    'fct_overnight_raw', 'fct_overnight_volflip', 'fct_overnight_turnflip', 'fct_overnight_modified',
    'fct_team_coin',
] #因子命名

t0 = time.time() # 记录开始时间


def log(msg):
    print(f'[{time.time()-t0:6.1f}s] {msg}', flush=True) #输出日志


# ---------------------------------------------------------------------------
# 工具函数: 按 ts_code 的滚动窗口统计
# ---------------------------------------------------------------------------
def roll_group(s, win, func):
    """
    对 MultiIndex (trade_date, ts_code) 的 Series 按 ts_code 分组滚动。
    实现: 交换索引为 ts_code-major 排序后整体 rolling, 再用组内位置掩码把
          跨 ts_code 边界(窗口不足 win 行)的行置为 NaN。
    func: 'mean' 或 'std'
    """
    w = s.swaplevel(0, 1).sort_index()            # 交换索引，即交换后数据的索引变成(ts_code, trade_date)
    pos = w.groupby(level=0).cumcount()           # 组内 0 基位置（按索引找位置而不是按标签）
    if func == 'mean':
        r = w.rolling(win).mean()         #当调用均值函数时就求均值
    else:
        r = w.rolling(win).std()                  # ddof=1, 与方案 1/19 一致
    r = r.mask(pos < win - 1)                     # 窗口跨 ts_code 边界 → NaN
    r = r.swaplevel(0, 1).sort_index()            # 恢复 (trade_date, ts_code)
    return r


# ---------------------------------------------------------------------------
# 读取数据
# ---------------------------------------------------------------------------
log('读取行情面板 (行情数据/daily) ...')
# 本因子只用到复权开收盘价与换手率; 面板区间 2021-01-01 ~ 2026-01-01
df = dl.load_price_panel(cols=['open_adj', 'close_adj', 'turnover_rate'], verbose=False)
log(f'数据形状: {df.shape}')
full_index = df.index                             # 索引 (trade_date, ts_code), date-major

# ---------------------------------------------------------------------------
# Step 1: 日度基础指标
# ---------------------------------------------------------------------------
g = df.groupby(level='ts_code') #按股票代码进行分组，索引还是 (trade_date, ts_code)
df['prev_close_adj'] = g['close_adj'].shift(1)      # close_{t-1}
df['prev_turnover'] = g['turnover_rate'].shift(1)   # turnover_{t-1}
df['prev2_turnover'] = g['turnover_rate'].shift(2)  # turnover_{t-2}

# 日间收益率: close_t / close_{t-1} - 1
df['R_interday'] = df['close_adj'] / df['prev_close_adj'] - 1.0
# 日内收益率: close_t / open_t - 1
df['R_intraday'] = df['close_adj'] / df['open_adj'] - 1.0
# 隔夜收益率: open_t / close_{t-1} - 1
df['R_overnight'] = df['open_adj'] / df['prev_close_adj'] - 1.0
# 换手率变化量: turnover_t - turnover_{t-1}
df['dturn'] = df['turnover_rate'] - df['prev_turnover']
# t-1 日换手率变化量: turnover_{t-1} - turnover_{t-2} (用于隔夜换手翻转)
df['dturn_lag'] = df['prev_turnover'] - df['prev2_turnover']
log('日度基础指标完成')

# ---------------------------------------------------------------------------
# Step 1.5: 日度截面统计量与"距离"
# ---------------------------------------------------------------------------
mkt = df.groupby('trade_date') #截面
df['mkt_dturn'] = mkt['dturn'].transform('mean')          # ΔTurnover_t 截面均值
df['mkt_dturn_lag'] = mkt['dturn_lag'].transform('mean')  # ΔTurnover_{t-1} 截面均值
df['mkt_ron'] = mkt['R_overnight'].transform('mean')      # 隔夜收益率截面均值

# 隔夜距离: D_t = |R_overnight_t - 市场均值_t|
df['D_on'] = (df['R_overnight'] - df['mkt_ron']).abs()
# 换手距离(t-1): D_turn,t-1 = |ΔTurnover_{t-1} - 市场均值_{t-1}|
df['D_turn_lag'] = (df['dturn_lag'] - df['mkt_dturn_lag']).abs()
df['mkt_D_turn_lag'] = df.groupby('trade_date')['D_turn_lag'].transform('mean')  # 换手距离截面均值
log('日度截面统计量完成')

# ---------------------------------------------------------------------------
# Step 2: 日度"换手翻转"判断 → 逐日翻转收益率
# ---------------------------------------------------------------------------
# 换手率变化量低于市场均值 → 硬币型 → 当日收益率翻转; 否则(球队型)保持不变
coin_interday = (df['dturn'] < df['mkt_dturn'])
coin_intraday = (df['dturn'] < df['mkt_dturn'])
coin_overnight = (df['D_turn_lag'] < df['mkt_D_turn_lag'])

df['R_interday_flip'] = np.where(coin_interday, -df['R_interday'], df['R_interday'])
df['R_intraday_flip'] = np.where(coin_intraday, -df['R_intraday'], df['R_intraday'])
df['D_on_flip'] = np.where(coin_overnight, -df['D_on'], df['D_on'])
log('换手翻转完成')

# ---------------------------------------------------------------------------
# Step 3: 按 ts_code 滚动 20 日 → 均值 / 标准差 (波动翻转用)
# ---------------------------------------------------------------------------
MEAN_COLS = ['R_interday', 'R_intraday', 'D_on', 'R_interday_flip', 'R_intraday_flip', 'D_on_flip']
STD_COLS = ['R_interday', 'R_intraday', 'D_on']

log('计算滚动 20 日均值/标准差 ...')
roll_mean = pd.DataFrame({c: roll_group(df[c], WIN, 'mean') for c in MEAN_COLS})
roll_std = pd.DataFrame({c: roll_group(df[c], WIN, 'std') for c in STD_COLS})
log('滚动统计完成')

# 截面标准差均值(逐日; 月底取值即月度截面均值)
cs_std = roll_std.groupby('trade_date').transform('mean')
# 波动率低于截面均值 → 硬币型 → 翻转; 否则(球队型)保持不变
flip_vol = roll_std < cs_std

fct = {
    # 基准
    'fct_interday_raw': roll_mean['R_interday'],
    'fct_intraday_raw': roll_mean['R_intraday'],
    'fct_overnight_raw': roll_mean['D_on'],          # 隔夜距离因子(基准)
    # 波动翻转
    'fct_interday_volflip': np.where(flip_vol['R_interday'], -roll_mean['R_interday'], roll_mean['R_interday']),
    'fct_intraday_volflip': np.where(flip_vol['R_intraday'], -roll_mean['R_intraday'], roll_mean['R_intraday']),
    'fct_overnight_volflip': np.where(flip_vol['D_on'], -roll_mean['D_on'], roll_mean['D_on']),
    # 换手翻转
    'fct_interday_turnflip': roll_mean['R_interday_flip'],
    'fct_intraday_turnflip': roll_mean['R_intraday_flip'],
    'fct_overnight_turnflip': roll_mean['D_on_flip'],
}
fct_df = pd.DataFrame(fct)

# 修正因子 = 波动翻转与换手翻转等权
fct_df['fct_interday_modified'] = (fct_df['fct_interday_volflip'] + fct_df['fct_interday_turnflip']) / 2.0
fct_df['fct_intraday_modified'] = (fct_df['fct_intraday_volflip'] + fct_df['fct_intraday_turnflip']) / 2.0
fct_df['fct_overnight_modified'] = (fct_df['fct_overnight_volflip'] + fct_df['fct_overnight_turnflip']) / 2.0
# 球队硬币最终因子 = 三个修正因子等权
fct_df['fct_team_coin'] = (fct_df['fct_interday_modified'] + fct_df['fct_intraday_modified'] + fct_df['fct_overnight_modified']) / 3.0
log('全部因子计算完成')

# ---------------------------------------------------------------------------
# Step 4: 月底取值 → 月内后向填充到日频
# ---------------------------------------------------------------------------
dates = df.index.get_level_values('trade_date').unique()
ds = pd.Series(dates, index=dates)
month_end = ds.groupby(dates.to_period('M')).max()          # 每个自然月最后一个交易日
month_end_set = set(month_end)
is_mend = fct_df.index.get_level_values('trade_date').isin(month_end_set)

fct_monthly = fct_df[is_mend]                      # 只在月底有值
log(f'月底时点数: {len(month_end)} 个, 月底因子行数: {len(fct_monthly)}')

# 前向填充: 每个交易日取"最近一个已过去的月底"的因子值(按 ts_code 分组 ffill)。
#   - 修正方案原 Step 7 的"月内后向填充": bfill 会把用当月全部数据算出的 F_T 填到月初,
#     月初买入前因子就用了未来信息 → 前视。ffill 使 F_T 从 T+1 起才可见, 无前视。
#   - 注意: 不能对扁平 MultiIndex 直接 ffill —— 按 (trade_date, ts_code) 排序后, 上一个非 NaN
#     行可能属于其他股票, 会错误交叉填充。必须按 ts_code 分组后再 ffill。
fct_full = fct_monthly.reindex(full_index)
fct_full = fct_full.groupby(level='ts_code', sort=False).ffill()
fct_full = fct_full.reindex(full_index)   # 恢复 (trade_date, ts_code) 排序
log('因子值已前向填充到日频 (无前视)')

# ---------------------------------------------------------------------------
# Step 5: 保存
# ---------------------------------------------------------------------------
fct_full = fct_full[FCT_COLS]
fct_full.to_parquet(OUT_FILE)
log(f'已保存 {OUT_FILE}: 形状 {fct_full.shape}')

# 简易统计输出
print('\n=== 最后一个月底因子截面统计 ===')
last_mend = fct_monthly.index.get_level_values('trade_date').max()
print(fct_monthly[FCT_COLS].xs(last_mend).describe().loc[['mean', 'std']].T.to_string())
print('\n=== 因子非NaN占比(日频回填后) ===')
print((fct_full.notna().mean()).round(4))
