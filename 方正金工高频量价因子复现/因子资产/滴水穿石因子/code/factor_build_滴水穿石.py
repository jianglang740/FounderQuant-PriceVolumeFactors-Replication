# -*- coding: utf-8 -*-
"""
“滴水穿石”因子构建
==================
基于方正证券《个股日内成交量周期性节奏刻画与"滴水穿石"因子构建——多因子选股系列研究之二十四》
(曹春晓, 2025)。

数据: <仓库根目录>/行情数据/minute/1min/year=YYYY/month=MM.parquet  (唯一数据源)
      分钟频取数统一走 pull_minute_amount.py (规范第九条): 09:31..15:00 共 240 根,
      研报"剔除集合竞价（开盘 1 分、收盘前 3 分钟）" → 日内序列 09:32..14:57, 共 236 根。

流水线 (规范第十条 分钟层 → 日度层 → 月度层):

  Step 1  分钟层 / 日度层 (逐股逐日)
          1) 取 09:32..14:57 的 236 根分钟成交量 v_k
          2) IQR 限幅: v'_k = clip(v_k, median - 3·IQR, median + 3·IQR)
          3) 去均值 + Hann 窗: y_k = (v'_k - mean(v')) · w_k
          4) rFFT → 功率谱 P(f) = |X_f|²
          5) 目标频带: 周期 2~5 分钟 → 频率 f ∈ [0.2, 0.5] cycles/min
             N=236, 频率间隔 1/236 → 频点 k = 48..118 (共 71 个)
          6) 日度因子 Daily_dscs = Σ_{k∈band} P_k / Σ_{k=1..118} P_k

  Step 2  月度层 (每月末, 个股自身过去 20 个交易日)
          fct_dscs = mean(Daily_dscs)          (对应研报"低频化（移动平滑）"版)
  Step 3  月度因子按个股前向填充(ffill)到日频面板 (无前视)

口径说明 (研报未写死、本文的取舍):
  * IQR 限幅的倍数在研报中只出现在图片里, 正文未给; 主口径取 median ± 3·IQR,
    --iqr 1.5 为敏感性。
  * 频率与频点: N=236 时 f=0.2 对应频点 47.2、f=0.5 对应 118; 取整后 48..118。
    不要按"周期四舍五入"选点, 否则边界的 2.0/5.0 分钟会被判错。
  * 去均值必须做: 否则直流分量吃掉绝大部分能量, 频带占比失去意义。
  * 序列恒定 (IQR=0 且全同值) → 去均值后为 0 → 总能量为 0 → 当日记缺失。
  * 月度层用 20 日均值 (规范第十条), 对应研报"低频化"版 (RankIC 10.87%);
    研报主表的 8.69% 是"直接用月末日频值", 本文不用那种取法。
  * 因子为**正向**: 2–5 分钟节奏性越强, 未来收益越高。

运行:
  python factor_build_滴水穿石.py
  python factor_build_滴水穿石.py --limit-days 5     # 冒烟测试 (另存)
  python factor_build_滴水穿石.py --iqr 1.5          # 敏感性: IQR 限幅倍数
  python factor_build_滴水穿石.py --exclude-bj       # 敏感性: 剔除北交所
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
U_LO, U_HI = 1, 236          # 09:32..14:57 → 236 根
N = U_HI - U_LO + 1
WIN = 20

BAND_LO, BAND_HI = 48, 118   # 0.2~0.5 cycles/min
TOT_LO, TOT_HI = 1, 118      # 排除直流分量

MINUTE_COLS = ['trade_date', 'ts_code', 'trade_time', 'vol']

FCT_COLS = ['fct_dscs']
DAILY_COLS = ['Daily_dscs']

POS_OF = np.full(24 * 60, -1, dtype=np.int16)
POS_OF[571:691] = np.arange(120)               # 09:31..11:30 → 0..119
POS_OF[781:901] = np.arange(120, 240)          # 13:01..15:00 → 120..239


def day_dscs(V, k_iqr=3.0):
    """V: (n,240) 分钟成交量 → (n,) 日度 2-5 分钟频带能量占比。"""
    X = V[:, U_LO:U_HI + 1]
    n = X.shape[0]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        med = np.nanmedian(X, axis=1)
        q25 = np.nanpercentile(X, 25, axis=1)
        q75 = np.nanpercentile(X, 75, axis=1)
        iqr = q75 - q25
        lo = med - k_iqr * iqr
        hi = med + k_iqr * iqr
        Xc = np.clip(X, lo[:, None], hi[:, None])
        Xc = np.where(np.isfinite(X), Xc, np.nan)
        mu = np.nanmean(Xc, axis=1)
        y = (Xc - mu[:, None])
        y = np.where(np.isfinite(y), y, 0.0)
        y = y * np.hanning(N)[None, :]
        F = np.fft.rfft(y, axis=1)             # (n, N/2+1=119)
        P = np.abs(F) ** 2
        band = P[:, BAND_LO:BAND_HI + 1].sum(axis=1)
        tot = P[:, TOT_LO:TOT_HI + 1].sum(axis=1)
        out = np.where(tot > 0, band / np.where(tot == 0, 1, tot), np.nan)
    # 全天无成交 / 序列恒定 (总能量为 0) → 缺失
    valid = np.isfinite(mu) & (tot > 0)
    return np.where(valid, out, np.nan)


def build_daily(start, end, by_date, k_iqr=3.0, limit_days=None, exclude_bj=False):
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
        V = df['vol'].to_numpy(dtype=float)[keep]
        del df, hm, pos_all, keep

        in_range = (dates >= t_begin) & (dates < t_end)
        if not in_range.all():
            dates, codes, pos = dates[in_range], codes[in_range], pos[in_range]
            V = V[in_range]
        if exclude_bj:
            m_bj = np.array([not c.endswith('.BJ') for c in codes]) if len(codes) else np.array([],
                                                                                                bool)
            if not m_bj.all():
                dates, codes, pos = dates[m_bj], codes[m_bj], pos[m_bj]
                V = V[m_bj]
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

            Vi = np.full((m, NBAR), np.nan)
            Vi[rr, pp] = V[a:b][sel_row]
            ds = day_dscs(Vi, k_iqr)
            pieces.append(pd.DataFrame({'trade_date': day, 'ts_code': codes_all[sub_codes][real],
                                        'Daily_dscs': ds}))

            n_days += 1
            if limit_days and n_days >= limit_days:
                break
        log(f'{y}-{mo:02d}: 累计 {n_days} 个交易日, 日度行数 {sum(len(p) for p in pieces):,}')
        if limit_days and n_days >= limit_days:
            break

    daily = pd.concat(pieces, ignore_index=True)
    n_all = len(daily)
    daily = daily.dropna(subset=DAILY_COLS)
    daily = daily.set_index(['trade_date', 'ts_code']).sort_index()
    log(f'日度面板: {len(daily):,} 行 (原始 {n_all:,}, 删 {n_all - len(daily):,} 行)')
    return daily


def month_end_dates(all_dates):
    dates = pd.Index(pd.to_datetime(all_dates)).sort_values()
    return pd.Series(dates, index=dates).groupby(dates.to_period('M')).max().to_numpy(), dates


def build_monthly(daily, all_dates, win=WIN):
    d = daily.reset_index().sort_values(['ts_code', 'trade_date']).reset_index(drop=True)
    r = d.groupby('ts_code', sort=False)['Daily_dscs'].rolling(win, min_periods=win)
    d['fct_dscs'] = r.mean().reset_index(level=0, drop=True).reindex(d.index)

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
    ap.add_argument('--iqr', type=float, choices=[3.0, 1.5], default=3.0,
                    help='IQR 限幅倍数 (median ± k·IQR)')
    ap.add_argument('--exclude-bj', action='store_true')
    args = ap.parse_args()

    log('Step 1 日频层: 读取价格面板 ...')
    price = dl.load_price_panel(start=args.start, end=args.end, cols=['close'], verbose=True)
    all_dates = np.sort(price.index.get_level_values('trade_date').unique())
    by_date = {d: sub.index.get_level_values('ts_code')
               for d, sub in price.groupby(level='trade_date', sort=False)}

    log('Step 2 分钟层 → 日度层: IQR 限幅 → 去均值+Hann → rFFT → 2-5 分钟频带占比 ...')
    daily = build_daily(args.start, args.end, by_date, args.iqr,
                        args.limit_days, args.exclude_bj)

    log('Step 3 月度层: 个股自身 20 日均值 ...')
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
    if args.iqr != 3.0:
        tags.append(f'iqr_{args.iqr:g}')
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
