# -*- coding: utf-8 -*-
"""
“多空博弈”因子构建
==================
基于方正证券《股票日内多空博弈激烈程度度量与"多空博弈"因子构建——多因子选股系列研究之十四》
(曹春晓, 2023)。

数据: <仓库根目录>/行情数据/minute/1min/year=YYYY/month=MM.parquet  (唯一数据源)
      分钟频取数统一走 pull_minute_amount.py (规范第九条): 09:31..15:00 共 240 根。
      本因子按研报剔除开盘前 5 分钟与收盘前 3 分钟, 日内全集 = 09:36..14:57, 共 232 根
      (0-based 位置 5..236)。

流水线 (规范第十条 分钟层 → 日度层 → 月度层):

  Step 1  分钟层 (逐股逐日, 232 根)
          过去 5 分钟收益率  r5_k = C_k / C_{k-5} - 1
          日内相对位置      pos_k = 0.5·[(C_k / min_{≤k} C - 1) + (C_k / max_{≤k} C - 1)]
          分钟振幅          amp_k = (H_k - L_k) / C_k

  Step 2  日度层 (三种"博弈"原始量)
          把当日分钟按某个排序键从小到大排序, 对排序后的量做"正序累积和 − 倒序累积和 再求和":
              D = Σ_m (N + 1 - 2m) · w_(m)          (m=1..N 为升序秩, w 为成交量/振幅)
          成交量博弈-收益率      D(V_k, 按 r5_k 排序)
          成交量博弈-日内相对位置 D(V_k, 按 pos_k 排序)
          振幅博弈              D(amp_k, 按 r5_k 排序)
          然后**逐日截面距离化**: z = (D - 截面均值) / 截面标准差, 取 |z| 作为该日过程量。

  Step 3  月度层 (每月末, 个股自身过去 20 个交易日)
          每个过程量: 月均 = mean, 月稳 = std(ddof=1), 合成 = 0.5·(月均 + 月稳)   (均负向)
          fct_vbs  = 0.5·(成交量博弈-收益率 + 成交量博弈-日内相对位置)
          fct_ab   = 振幅博弈
          fct_dkby = 0.5·(fct_vbs + fct_ab)                                    (多空博弈)
  Step 4  月度因子按个股前向填充(ffill)到日频面板, 与日频索引对齐 (无前视)

口径说明 (研报未写死、本文的取舍):
  * "正序成交量之和"按"排序后的累积和"理解 (否则两个总和相等、差恒为 0); 再对秩加权求和,
    等价于 Σ_m (N+1-2m)w_(m), 秩 m 按升序、并列按时间先后 (稳定排序)。
  * 日内相对位置的"此前"取**含当前分钟**的运行最低/最高价; 振幅用分钟最高/最低/收盘。
  * 均值距离化 = 当日截面 z 后取绝对值; 截面只有单一值或标准差为 0 时该日为 0/空。
  * 合成全部用原始值等权 (各分量都是同量纲的 |z| 或同量纲的均值/标准差)。
  * 因子整体为**负向**: 博弈越激烈/越稳定, 未来收益越低 (研报 IC 全负)。

运行:
  python factor_build_多空博弈.py
  python factor_build_多空博弈.py --limit-days 5      # 冒烟测试 (另存)
  python factor_build_多空博弈.py --exclude-bj        # 敏感性: 剔除北交所
"""

import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import data_loader as dl          # noqa: E402
import pull_minute_amount as mp   # noqa: E402

t0 = time.time()


def log(msg):
    print(f'[{time.time() - t0:7.1f}s] {msg}', flush=True)


BASE = os.path.dirname(_HERE)
FCT_OUT = os.path.join(BASE, 'fct_df.parquet')

NBAR = 240
U_LO, U_HI = 5, 236      # 09:36..14:57
WIN = 20

MINUTE_COLS = ['trade_date', 'ts_code', 'trade_time', 'high', 'low', 'close', 'vol']

FCT_COLS = ['fct_bsr_mean', 'fct_bsr_std', 'fct_bsr',
            'fct_bsp_mean', 'fct_bsp_std', 'fct_bsp', 'fct_vbs',
            'fct_amp_mean', 'fct_amp_std', 'fct_ab', 'fct_dkby']
DAILY_COLS = ['Daily_bsr', 'Daily_bsp', 'Daily_amp']

POS_OF = np.full(24 * 60, -1, dtype=np.int16)
POS_OF[571:691] = np.arange(120)               # 09:31..11:30 → 0..119
POS_OF[781:901] = np.arange(120, 240)          # 13:01..15:00 → 120..239

UNIV = np.zeros(NBAR, bool)
UNIV[U_LO:U_HI + 1] = True                     # 09:36..14:57


def _rank_weighted_sum(key, w, valid):
    """把 w 按 key 升序排序后, 用秩权重 (N+1-2m) 加权求和 (研报的"正序累积和−倒序累积和")."""
    n = key.shape[0]
    k = np.where(valid, key, np.inf)
    order = np.argsort(k, axis=1, kind='stable')
    wv = np.take_along_axis(np.where(valid, w, 0.0), order, axis=1)
    n_valid = valid.sum(axis=1)
    m = np.arange(1, NBAR + 1)[None, :]
    wt = np.where(m <= n_valid[:, None], (n_valid[:, None] + 1 - 2 * m).astype(float), 0.0)
    out = np.sum(wv * wt, axis=1)
    out[n_valid < 2] = np.nan
    return out


def day_game(H, L, C, V):
    """单个交易日 (n,240) 矩阵 → 三个日度原始量 (未做距离化, 已做截面距离化见下)。"""
    n = C.shape[0]
    with np.errstate(divide='ignore', invalid='ignore'):
        r5 = np.full((n, NBAR), np.nan)
        r5[:, 5:] = C[:, 5:] / C[:, :-5] - 1.0
        amp = np.where(C > 0, (H - L) / C, np.nan)

        # 运行最低/最高 (含当前分钟, 从当日第一根开始)
        runmin = np.minimum.accumulate(C, axis=1)
        runmax = np.maximum.accumulate(C, axis=1)
        pos = 0.5 * ((C / runmin - 1.0) + (C / runmax - 1.0))

    r1 = _rank_weighted_sum(r5, V, np.isfinite(r5) & np.isfinite(V) & UNIV)
    r2 = _rank_weighted_sum(pos, V, np.isfinite(pos) & np.isfinite(V) & UNIV)
    a1 = _rank_weighted_sum(r5, amp, np.isfinite(r5) & np.isfinite(amp) & UNIV)

    # 逐日截面均值距离化: z 后取绝对值
    def dist(x):
        mu = np.nanmean(x)
        sd = np.nanstd(x, ddof=1)
        if not np.isfinite(sd) or sd == 0:
            return np.where(np.isfinite(x), 0.0, np.nan)
        return np.abs((x - mu) / sd)

    return dist(r1), dist(r2), dist(a1)


def build_daily(start, end, by_date, limit_days=None, exclude_bj=False):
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
        H = df['high'].to_numpy(dtype=float)[keep]
        L = df['low'].to_numpy(dtype=float)[keep]
        C = df['close'].to_numpy(dtype=float)[keep]
        V = df['vol'].to_numpy(dtype=float)[keep]
        del df, hm, pos_all, keep

        in_range = (dates >= t_begin) & (dates < t_end)
        if not in_range.all():
            dates, codes, pos = dates[in_range], codes[in_range], pos[in_range]
            H, L, C, V = H[in_range], L[in_range], C[in_range], V[in_range]
        if exclude_bj:
            m_bj = np.array([not c.endswith('.BJ') for c in codes]) if len(codes) else np.array([],
                                                                                                bool)
            if not m_bj.all():
                dates, codes, pos = dates[m_bj], codes[m_bj], pos[m_bj]
                H, L, C, V = H[m_bj], L[m_bj], C[m_bj], V[m_bj]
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
            m = int(real.sum())

            Hi = np.full((m, NBAR), np.nan)
            Li = np.full((m, NBAR), np.nan)
            Ci = np.full((m, NBAR), np.nan)
            Vi = np.full((m, NBAR), np.nan)
            Hi[rr, pp] = H[a:b][sel_row]
            Li[rr, pp] = L[a:b][sel_row]
            Ci[rr, pp] = C[a:b][sel_row]
            Vi[rr, pp] = V[a:b][sel_row]

            bsr, bsp, ab = day_game(Hi, Li, Ci, Vi)
            pieces.append(pd.DataFrame({'trade_date': day, 'ts_code': codes_all[sub_codes][real],
                                        'Daily_bsr': bsr, 'Daily_bsp': bsp, 'Daily_amp': ab}))

            n_days += 1
            if limit_days and n_days >= limit_days:
                break
        log(f'{y}-{mo:02d}: 累计 {n_days} 个交易日, 日度行数 {sum(len(p) for p in pieces):,}')
        if limit_days and n_days >= limit_days:
            break

    daily = pd.concat(pieces, ignore_index=True)
    n_all = len(daily)
    daily = daily.dropna(subset=DAILY_COLS, how='all')
    daily = daily.set_index(['trade_date', 'ts_code']).sort_index()
    log(f'日度面板: {len(daily):,} 行 (原始 {n_all:,}, 删 {n_all - len(daily):,} 行)')
    return daily


def month_end_dates(all_dates):
    dates = pd.Index(pd.to_datetime(all_dates)).sort_values()
    return pd.Series(dates, index=dates).groupby(dates.to_period('M')).max().to_numpy(), dates


def build_monthly(daily, all_dates, win=WIN):
    d = daily.reset_index().sort_values(['ts_code', 'trade_date']).reset_index(drop=True)

    def roll_mean_std(src, base):
        r = d.groupby('ts_code', sort=False)[src].rolling(win, min_periods=win)
        d[base + '_mean'] = r.mean().reset_index(level=0, drop=True).reindex(d.index)
        d[base + '_std'] = r.std().reset_index(level=0, drop=True).reindex(d.index)
        d[base] = 0.5 * d[base + '_mean'] + 0.5 * d[base + '_std']

    roll_mean_std('Daily_bsr', 'fct_bsr')
    roll_mean_std('Daily_bsp', 'fct_bsp')
    roll_mean_std('Daily_amp', 'fct_amp')
    d['fct_ab'] = d['fct_amp']          # 振幅博弈合成 (mean/std 已按 fct_amp_* 命名)
    d['fct_vbs'] = 0.5 * d['fct_bsr'] + 0.5 * d['fct_bsp']
    d['fct_dkby'] = 0.5 * d['fct_vbs'] + 0.5 * d['fct_ab']

    mends, _ = month_end_dates(all_dates)
    f = d[d['trade_date'].isin(set(mends))].copy()
    f = f.dropna(subset=FCT_COLS, how='all')
    log(f'月末截面: {len(f):,} 行 × {f["trade_date"].nunique()} 个月底')
    return f.set_index(['trade_date', 'ts_code']).sort_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--start', default=dl.START)
    ap.add_argument('--end', default=dl.END)
    ap.add_argument('--limit-days', type=int, default=None)
    ap.add_argument('--exclude-bj', action='store_true')
    args = ap.parse_args()

    log('Step 1 日频层: 读取价格面板 ...')
    price = dl.load_price_panel(start=args.start, end=args.end, cols=['close'], verbose=True)
    all_dates = np.sort(price.index.get_level_values('trade_date').unique())
    by_date = {d: sub.index.get_level_values('ts_code')
               for d, sub in price.groupby(level='trade_date', sort=False)}

    log('Step 2 分钟层 → 日度层: 232 根, 三种博弈排序 + 距离化 ...')
    daily = build_daily(args.start, args.end, by_date, args.limit_days, args.exclude_bj)

    log('Step 3 月度层: 个股自身 20 日均值/标准差, 等权合成 ...')
    fct = build_monthly(daily, all_dates)
    fct = fct[FCT_COLS]
    log(f'月度因子面板: {len(fct):,} 行 (月底 × 股票)')

    price_index = price.index.sort_values()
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
        print(fct.loc[last_d].describe().loc[['mean', 'std', 'count']].T.round(6).to_string())


if __name__ == '__main__':
    main()
