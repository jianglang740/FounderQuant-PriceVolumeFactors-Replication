# -*- coding: utf-8 -*-
"""
“飞蛾扑火”因子构建
==================
基于方正证券《个股股价跳跃及其对振幅因子的改进——多因子选股系列研究之六》
(曹春晓, 2022-08)。

数据: <仓库根目录>/行情数据/minute/1min/year=YYYY/month=MM.parquet  (唯一数据源)
      分钟频取数统一走 pull_minute_amount.py (规范第九条), 本因子取 09:31..15:00 共 240 根,
      再按研报“剔除开盘和收盘”使用 09:32..14:59 的 238 个分钟收益率。
      日频取 行情数据/daily (high_adj/low_adj/close_adj 与股票池)。

流水线 (规范第十条 分钟层 → 日度层 → 月度层):

  Step 1  分钟层 (逐股逐日, 238 个分钟收益率)
          单利收益率  r_t = C_t / C_{t−1} − 1
          连续复利    x_t = ln(C_t / C_{t−1})
          单复利差    d_t = r_t − x_t
          泰勒残项    J_t = 2·d_t − x_t²
  Step 2  日度层
          日跳跃度 Daily_jump = mean_t(J_t)                     (研报 2.1)
          振幅       amp_t = (H_t − L_t) / C_{t−1}              (日频复权价)
          修正振幅1: 当日截面均值 m = mean(日跳跃度),
                     日跳跃度 < m → 太阳型 → amp × (−1); 否则 → 火把型 → amp × 1
          修正振幅2: 单利 r2 = H_t / L_{t−1} − 1, 连续复利 x2 = ln(H_t / L_{t−1}),
                     泰勒残项 J2 = 2(r2 − x2) − x2², 同样按当日截面均值翻转 amp
  Step 3  月度层 (每月末, 个股自身过去 20 个交易日)
          fct_jump_mean = mean(Daily_jump)       fct_jump_std = std(Daily_jump, ddof=1)
          fct_jump      = 0.5 × 月均 + 0.5 × 月稳                 (研报 2.1, 同为负向)
          fct_amp_rev1  = mean(翻转振幅1)        fct_amp_rev2 = mean(翻转振幅2)
          fct_amp_rev   = 0.5 × 修正1 + 0.5 × 修正2               (研报 2.5, 同为负向)
          fct_fmph      = 0.5 × rank(月跳跃度) + 0.5 × rank(修正振幅)  (研报 2.6;
                          跳跃度厚尾, 用截面百分位秩等权而非 z, 见下)
  Step 4  月度因子按个股前向填充(ffill)到日频面板, 与日频索引对齐 (无前视)

口径说明 (研报未写死、本文的取舍):
  * 分钟层“剔除开盘和收盘”按项目惯例取 09:32..14:59 的 238 个收益率
    (09:31 的收益率含隔夜跳空, 15:00 属收盘集合竞价, 均剔除)。
  * 日跳跃度是日内所有泰勒残项的**算术平均**, 空值不补。
  * 振幅与日频最高/最低价用**复权价**: 振幅的分子跨同一天(同一 adj_factor), 分母是前一交易日的
    复权收盘价, 三者口径必须一致。
  * 月跳跃度与修正振幅各自的两个分量量纲相同, 直接等权; “飞蛾扑火”的两个分量量纲不同
    (跳跃度 O(1e-9), 振幅 O(1e-2)) 且跳跃度极端厚尾, 故先用当月截面百分位秩做等权
    (对秩等权; z 会让合成排序被振幅支配, 详见文档 §3.6)。

运行:
  python factor_build_飞蛾扑火.py
  python factor_build_飞蛾扑火.py --limit-days 5     # 冒烟测试 (另存, 不覆盖正式产物)
  python factor_build_飞蛾扑火.py --exclude-bj       # 敏感性: 剔除北交所
"""

import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

# 显式把本目录加入 sys.path: 用 `python -I` 运行时不会自动加脚本目录, 同目录 import 会失败
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import data_loader as dl          # noqa: E402  日频面板 + 样本区间常量
import pull_minute_amount as mp   # noqa: E402  分钟频数据获取 (规范第九条统一入口)

t0 = time.time()


def log(msg):
    print(f'[{time.time() - t0:7.1f}s] {msg}', flush=True)


BASE = os.path.dirname(_HERE)                 # 因子资产/飞蛾扑火因子/
FCT_OUT = os.path.join(BASE, 'fct_df.parquet')

NBAR = 240       # 09:31..11:30 (120) + 13:01..15:00 (120)
R_LO, R_HI = 1, 238   # 使用的分钟收益率下标 (09:32..14:59), 共 238 个
WIN = 20         # 日度 → 月度的窗口长度

MINUTE_COLS = ['trade_date', 'ts_code', 'trade_time', 'close']

FCT_COLS = ['fct_jump_mean', 'fct_jump_std', 'fct_jump',
            'fct_amp_rev1', 'fct_amp_rev2', 'fct_amp_rev', 'fct_fmph']
DAILY_COLS = ['Daily_jump', 'Daily_amp_rev1', 'Daily_amp_rev2']

# 分钟数 (hour*60+minute) → 当日 bar 位置 0..239
POS_OF = np.full(24 * 60, -1, dtype=np.int16)
POS_OF[571:691] = np.arange(120)               # 09:31..11:30 → 0..119
POS_OF[781:901] = np.arange(120, 240)          # 13:01..15:00 → 120..239


# ---------------------------------------------------------------------------
# 分钟层 → 日跳跃度
# ---------------------------------------------------------------------------
def day_jump(C):
    """C: (n, 240) 分钟收盘价矩阵 → (n,) 日跳跃度 (日内泰勒残项的均值)。"""
    with np.errstate(divide='ignore', invalid='ignore'):
        p = C[:, 1:] / C[:, :-1]               # 1..239 的分钟价格比
        u = p - 1.0                             # 单利收益率
        x = np.log1p(u)                         # 连续复利 (数值稳定的 ln(1+u))
        j = 2.0 * (u - x) - x * x              # 泰勒残项
    j = j[:, (R_LO - 1):(R_HI - 1) + 1]        # 取 09:32..14:59 的 238 个
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmean(j, axis=1)


# ---------------------------------------------------------------------------
# 分钟层 → 日度跳跃面板: 逐交易日
# ---------------------------------------------------------------------------
def build_daily_jump(start, end, by_date, limit_days=None, exclude_bj=False):
    pieces = []
    n_days = 0
    t_begin, t_end = pd.Timestamp(start), pd.Timestamp(end)
    for y, mo, path in mp.iter_minute_months(start, end):
        df = pd.read_parquet(path, columns=MINUTE_COLS)
        hm = (df['trade_time'].dt.hour * 60 + df['trade_time'].dt.minute).to_numpy()
        pos_all = POS_OF[hm]
        keep = pos_all >= 0
        dates = df['trade_date'].to_numpy()[keep]
        codes = df['ts_code'].to_numpy()[keep]
        pos = pos_all[keep]
        C = df['close'].to_numpy(dtype=float)[keep]
        del df, hm, pos_all, keep

        in_range = (dates >= t_begin) & (dates < t_end)
        if not in_range.all():
            dates, codes, pos = dates[in_range], codes[in_range], pos[in_range]
            C = C[in_range]
        if exclude_bj:
            m_bj = np.array([not c.endswith('.BJ') for c in codes]) if len(codes) else np.array([],
                                                                                                bool)
            if not m_bj.all():
                dates, codes, pos = dates[m_bj], codes[m_bj], pos[m_bj]
                C = C[m_bj]
        if len(dates) == 0:
            continue
        if not np.all(dates[1:] >= dates[:-1]):
            raise ValueError(f'{path} 未按 trade_date 排序, 日块切分假设不成立')

        ids_all, codes_all = pd.factorize(codes, sort=True)
        codes_all = np.asarray(codes_all)
        bnd = np.concatenate(([0], np.flatnonzero(dates[1:] != dates[:-1]) + 1,
                              [len(dates)]))

        for i in range(len(bnd) - 1):
            a, b = int(bnd[i]), int(bnd[i + 1])
            day = pd.Timestamp(dates[a])
            dm = by_date.get(day)
            if dm is None:
                continue

            sub_codes, sub_ids = np.unique(ids_all[a:b], return_inverse=True)
            real = dm.get_indexer(codes_all[sub_codes]) >= 0
            if not real.any():
                continue
            remap = np.full(len(sub_codes), -1, dtype=np.int32)
            remap[real] = np.arange(int(real.sum()))
            row_map = remap[sub_ids]
            sel_row = row_map >= 0
            rr = row_map[sel_row]
            pp = pos[a:b][sel_row]
            n = int(real.sum())

            Ci = np.full((n, NBAR), np.nan)
            Ci[rr, pp] = C[a:b][sel_row]
            jv = day_jump(Ci)
            pieces.append(pd.DataFrame({'trade_date': day, 'ts_code': codes_all[sub_codes][real],
                                        'Daily_jump': jv}))

            n_days += 1
            if limit_days and n_days >= limit_days:
                break
        log(f'{y}-{mo:02d}: 累计 {n_days} 个交易日, 日度行数 {sum(len(p) for p in pieces):,}')
        if limit_days and n_days >= limit_days:
            break

    daily = pd.concat(pieces, ignore_index=True)
    daily = daily.set_index(['trade_date', 'ts_code']).sort_index()
    log(f'日跳跃度面板: {len(daily):,} 行 (非空 {daily["Daily_jump"].notna().sum():,})')
    return daily


# ---------------------------------------------------------------------------
# 日度层: 振幅、两种翻转、两个修正振幅
# ---------------------------------------------------------------------------
def build_daily_panel(jump, start, end):
    price = dl.load_price_panel(start=start, end=end,
                                cols=['high_adj', 'low_adj', 'close_adj'], verbose=True)
    d = price.reset_index().sort_values(['ts_code', 'trade_date']).reset_index(drop=True)
    g = d.groupby('ts_code', sort=False)
    d['pre_close'] = g['close_adj'].shift(1)
    d['pre_low'] = g['low_adj'].shift(1)
    with np.errstate(divide='ignore', invalid='ignore'):
        amp = (d['high_adj'] - d['low_adj']) / d['pre_close']
        # 日频跳跃 (修正振幅2): 从前一日最低价到当日最高价
        p2 = d['high_adj'] / d['pre_low']
        u2 = p2 - 1.0
        x2 = np.log1p(u2)
        j2 = 2.0 * (u2 - x2) - x2 * x2
    d['amp'] = amp
    d['j2'] = j2
    d = d.set_index(['trade_date', 'ts_code']).sort_index()

    # 合并分钟跳跃度
    d = d.join(jump, how='left')

    # 当日截面均值 → 翻转
    dt = d.index.get_level_values('trade_date')
    m1 = d.groupby(level='trade_date')['Daily_jump'].transform('mean')
    m2 = d.groupby(level='trade_date')['j2'].transform('mean')
    d['Daily_amp_rev1'] = np.where(d['Daily_jump'] < m1, -d['amp'], d['amp'])
    d['Daily_amp_rev2'] = np.where(d['j2'] < m2, -d['amp'], d['amp'])
    d.loc[d['Daily_jump'].isna(), 'Daily_amp_rev1'] = np.nan
    d.loc[d['j2'].isna(), 'Daily_amp_rev2'] = np.nan
    d = d[DAILY_COLS]
    d = d.dropna(subset=DAILY_COLS, how='all')
    log(f'日度面板: {len(d):,} 行')
    return d


# ---------------------------------------------------------------------------
# 月度层
# ---------------------------------------------------------------------------
def month_end_dates(all_dates):
    dates = pd.Index(pd.to_datetime(all_dates)).sort_values()
    return pd.Series(dates, index=dates).groupby(dates.to_period('M')).max().to_numpy(), dates


def build_monthly(daily, all_dates, win=WIN):
    d = daily.reset_index().sort_values(['ts_code', 'trade_date']).reset_index(drop=True)

    r = d.groupby('ts_code', sort=False)['Daily_jump'].rolling(win, min_periods=win)
    d['fct_jump_mean'] = r.mean().reset_index(level=0, drop=True).reindex(d.index)
    d['fct_jump_std'] = r.std().reset_index(level=0, drop=True).reindex(d.index)
    d['fct_jump'] = 0.5 * d['fct_jump_mean'] + 0.5 * d['fct_jump_std']

    r = d.groupby('ts_code', sort=False)['Daily_amp_rev1'].rolling(win, min_periods=win)
    d['fct_amp_rev1'] = r.mean().reset_index(level=0, drop=True).reindex(d.index)
    r = d.groupby('ts_code', sort=False)['Daily_amp_rev2'].rolling(win, min_periods=win)
    d['fct_amp_rev2'] = r.mean().reset_index(level=0, drop=True).reindex(d.index)
    d['fct_amp_rev'] = 0.5 * d['fct_amp_rev1'] + 0.5 * d['fct_amp_rev2']

    mends, _ = month_end_dates(all_dates)
    f = d[d['trade_date'].isin(set(mends))].copy()

    # 飞蛾扑火: 月跳跃度与修正振幅量纲不同 (1e-9 vs 1e-2), 且跳跃度极端厚尾
    # (中位数 ~1e-9、99 分位 ~1e-7、极值 ~1e-5)。截面 z 后, 跳跃度的 z 在绝大多数股票上
    # 接近 0、少数极端值 ±几十, 等权相加的**排序**几乎完全由振幅决定 (与振幅秩相关 0.996);
    # 改用当月截面百分位秩后等权, 两个分量才真正各占一半的排序信息:
    # 合成 IC 由 z 口径的 -7.9% 提升到 -8.7%, 与研报“合成(-8.90%)强于两个分量”的关系一致。
    for c in ('fct_jump', 'fct_amp_rev'):
        f[c + '_rk'] = f.groupby('trade_date')[c].rank(pct=True)
    f['fct_fmph'] = 0.5 * f['fct_jump_rk'] + 0.5 * f['fct_amp_rev_rk']

    f = f.dropna(subset=FCT_COLS, how='all')
    log(f'月末截面: {len(f):,} 行 × {f["trade_date"].nunique()} 个月底')
    return f.set_index(['trade_date', 'ts_code']).sort_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--start', default=dl.START)
    ap.add_argument('--end', default=dl.END)
    ap.add_argument('--limit-days', type=int, default=None, help='只跑前 N 个交易日(冒烟测试)')
    ap.add_argument('--exclude-bj', action='store_true',
                    help='股票池剔除北交所 (.BJ); 研报样本期尚无北交所')
    args = ap.parse_args()

    log('Step 1 日频层: 读取价格面板 (界定当日真实交易的股票) ...')
    price = dl.load_price_panel(start=args.start, end=args.end, cols=['close'], verbose=True)
    all_dates = np.sort(price.index.get_level_values('trade_date').unique())
    by_date = {d: sub.index.get_level_values('ts_code')
               for d, sub in price.groupby(level='trade_date', sort=False)}
    del price

    log('Step 2 分钟层 → 日跳跃度: 每日 238 个分钟收益率 ...')
    jump = build_daily_jump(args.start, args.end, by_date, args.limit_days, args.exclude_bj)

    log('Step 3 日度层: 振幅 + 截面翻转 → 修正振幅 1/2 ...')
    daily = build_daily_panel(jump, args.start, args.end)

    log('Step 4 月度层: 个股自身 20 日 rolling + 截面 z 合成 ...')
    fct = build_monthly(daily, all_dates)
    fct = fct[FCT_COLS]
    log(f'月度因子面板: {len(fct):,} 行 (月底 × 股票)')

    price_index = dl.load_price_panel(start=args.start, end=args.end, cols=['close'],
                                      verbose=False).index.sort_values()
    fct_full = fct.reindex(price_index).groupby(level='ts_code', sort=False).ffill()
    fct_full = fct_full.reindex(price_index)

    out_path = FCT_OUT
    tags = []
    if args.limit_days:
        tags.append(f'smoke_{args.limit_days}d')
    if args.exclude_bj:
        tags.append('exclude_bj')
    if tags:
        out_path = os.path.join(BASE, 'fct_df.' + '.'.join(tags) + '.parquet')
        log(f'⚠️ 非默认口径: 不覆盖正式产物, 改写 {out_path}')
    tmp = out_path + '.tmp'
    fct_full.to_parquet(tmp)
    os.replace(tmp, out_path)
    log(f'已保存 {out_path}: {fct_full.shape}, 非 NaN 占比 {fct_full.notna().mean().mean():.4f}')

    print(f'\n日度行数 {len(daily):,}; 月度行数 {len(fct):,}')
    print('日度列非空占比:'); print(daily[DAILY_COLS].notna().mean().round(4).to_string())
    print('\n月度列非空占比:'); print(fct.notna().mean().round(4).to_string())
    if len(fct):
        last_d = fct.index.get_level_values('trade_date').max()
        print(f'\n=== 最后一个月底({pd.Timestamp(last_d).date()}) 因子截面统计 ===')
        print(fct.loc[last_d].describe().loc[['mean', 'std', 'count']].T.round(8).to_string())


if __name__ == '__main__':
    main()
