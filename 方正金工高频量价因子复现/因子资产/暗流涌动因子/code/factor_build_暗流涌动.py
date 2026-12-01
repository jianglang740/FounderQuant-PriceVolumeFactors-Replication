# -*- coding: utf-8 -*-
"""
“暗流涌动”因子构建
==================
基于方正证券《个股日内成交量分布特征与日内流动性弹性刻画——多因子选股系列研究之二十三》
(曹春晓, 2025-08-27)。

数据: <仓库根目录>/行情数据/minute/1min/year=YYYY/month=MM.parquet  (唯一数据源)
      + 行情数据/daily (当日开盘价, 仅用于弹性子因子的分母)
      分钟频取数统一走 pull_minute_amount.py (规范第九条): 09:31..15:00 共 240 根。

流水线 (规范第十条 分钟层 → 日度层 → 月度层):

  子因子 A: 成交量熵值
    Step 1  分钟相对成交量 r_k = v_k / V_k          (V_k = 全市场第 k 分钟成交量之和)
    Step 2  240 分钟按时间顺序切 48 段 (每段 5 根, 午休不跨段, 上午 24 段 + 下午 24 段)
            p_g = 第 g 段相对成交量 / 全日相对成交量之比
            H = -Σ_{p_g>0} p_g ln p_g                 (香农熵, 自然对数)
            日度距离 Daily_ent = |H - 当日截面均值|
  子因子 B: 日内流动性弹性
    Step 1  剔除开盘与收盘: 09:32..14:59 共 238 根
            激增时刻: v_k > 2 × mean(v_{k-5..k-1}); 其余为普通时刻
            分钟幅度 amp_k = (H_k - L_k) / 当日开盘价
    Step 2  sens = mean(amp|激增) / mean(amp|普通);  elas = 1 - sens
            日度距离 Daily_elas = |elas - 当日截面均值|
  月度层 (每月末, 个股自身过去 20 个交易日)
    fct_ent_mean/std/ent   = 20 日均值/标准差/等权       (负向)
    fct_elas_mean/std/elas = 同上                         (负向)
    fct_anliu = 0.5 × z(fct_ent) + 0.5 × z(fct_elas)      (负向; 两列量纲不同, 先截面 z)
  Step 4  月度因子按个股前向填充(ffill)到日频面板 (无前视)

口径说明 (研报未写死、本文的取舍):
  * 相对成交量的全市场分母用**当日全部有分钟数据的股票** (不做 ST/次新过滤, 避免分母随过滤漂移);
    过滤只作用于因子值的截面 (由回测框架的 preprocess_data 完成)。
  * 熵用自然对数; p_g=0 约定 0·ln0=0; 当日 48 段全为 0 时整日记缺失。
  * "超过过去 5 分钟均量 1 倍"按"超过 100%"理解: v > 2×均值 (主口径); --surge 1x 为敏感性。
  * 幅度分母取当日开盘价; 由于同日内为常数, 它在"激增均值/普通均值"的比值中会约掉,
    因此这一取舍对弹性系数没有影响。
  * 两个子因子合成"暗流涌动"时量纲不同 (熵 ~0-4, 弹性 ~±1), 先当月截面 z 再等权。
  * 因子整体为**负向**: 偏离市场状态越远 (熵太高/太低, 流动性弹性太大/太小), 未来收益越低。

运行:
  python factor_build_暗流涌动.py
  python factor_build_暗流涌动.py --limit-days 5     # 冒烟测试 (另存)
  python factor_build_暗流涌动.py --surge 1x         # 敏感性: 激增阈值用 v>mean5
  python factor_build_暗流涌动.py --exclude-bj       # 敏感性: 剔除北交所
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
WIN = 20
ENT_LO, ENT_HI = 0, 239          # 熵: 全天 240 根
ELA_LO, ELA_HI = 1, 238          # 弹性: 09:32..14:59
N_BIN = 48

MINUTE_COLS = ['trade_date', 'ts_code', 'trade_time', 'open', 'high', 'low', 'close', 'vol']

FCT_COLS = ['fct_ent_mean', 'fct_ent_std', 'fct_ent',
            'fct_elas_mean', 'fct_elas_std', 'fct_elas', 'fct_anliu']
DAILY_COLS = ['Daily_ent', 'Daily_elas']

POS_OF = np.full(24 * 60, -1, dtype=np.int16)
POS_OF[571:691] = np.arange(120)               # 09:31..11:30 → 0..119
POS_OF[781:901] = np.arange(120, 240)          # 13:01..15:00 → 120..239


def day_entropy(V):
    """V: (n,240) 分钟成交量 → (n,) 日度熵的截面距离。"""
    n = V.shape[0]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        Vmkt = np.nansum(V, axis=0)                       # 全市场每分钟成交量合计
        with np.errstate(divide='ignore', invalid='ignore'):
            R = V / Vmkt[None, :]                          # 相对成交量
        R = np.where(np.isfinite(R), R, 0.0)
        bins = np.stack([R[:, :120].reshape(n, 24, 5).sum(2),
                         R[:, 120:].reshape(n, 24, 5).sum(2)], axis=1).reshape(n, N_BIN)
        tot = bins.sum(axis=1)
        p = np.where(tot[:, None] > 0, bins / np.where(tot == 0, 1, tot)[:, None], 0.0)
        H = -np.sum(np.where(p > 0, p * np.log(p), 0.0), axis=1)
    H = np.where(tot > 0, H, np.nan)
    mu = np.nanmean(H)
    return np.abs(H - mu)


def day_elasticity(H, L, V, open_d, surge_mult=2.0, amp_mode='day', O=None):
    """日度弹性距离。激增 = 量 > surge_mult × 过去 5 分钟均量。"""
    n = V.shape[0]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        # 过去 5 分钟均量: k-5..k-1
        sw = np.lib.stride_tricks.sliding_window_view(V, 5, axis=1)   # 窗口 s..s+4
        mean5 = np.full((n, NBAR), np.nan)
        mean5[:, 5:] = sw.mean(axis=2)[:, :NBAR - 5]                                # mean5[k] = mean(V[k-5:k])
        del sw
        ok = np.isfinite(V) & np.isfinite(mean5)
        in_u = np.zeros(NBAR, bool)
        in_u[ELA_LO:ELA_HI + 1] = True
        valid = ok & in_u[None, :]
        surge = valid & (V > surge_mult * mean5)
        normal = valid & ~surge
        with np.errstate(divide='ignore', invalid='ignore'):
            denom = open_d[:, None] if amp_mode == 'day' else O
            amp = (H - L) / denom
        amp = np.where(np.isfinite(amp) & valid, amp, np.nan)
        ms = np.nanmean(np.where(surge, amp, np.nan), axis=1)
        mn = np.nanmean(np.where(normal, amp, np.nan), axis=1)
        ns = surge.sum(axis=1)
        nn = normal.sum(axis=1)
        sens = ms / mn
        elas = 1.0 - sens
    elas = np.where((ns > 0) & (nn > 0) & np.isfinite(elas), elas, np.nan)
    mu = np.nanmean(elas)
    return np.abs(elas - mu)


def build_daily(start, end, by_date, surge_mult=2.0, limit_days=None, exclude_bj=False,
                amp_mode='day'):
    pieces = []
    n_days = 0
    t_begin, t_end = pd.Timestamp(start), pd.Timestamp(end)
    price_open = dl.load_price_panel(start=start, end=end, cols=['open'], verbose=False)['open']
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
        O = df['open'].to_numpy(dtype=float)[keep]
        V = df['vol'].to_numpy(dtype=float)[keep]
        del df, hm, pos_all, keep

        in_range = (dates >= t_begin) & (dates < t_end)
        if not in_range.all():
            dates, codes, pos = dates[in_range], codes[in_range], pos[in_range]
            H, L, O, V = H[in_range], L[in_range], O[in_range], V[in_range]
        if exclude_bj:
            m_bj = np.array([not c.endswith('.BJ') for c in codes]) if len(codes) else np.array([],
                                                                                                bool)
            if not m_bj.all():
                dates, codes, pos = dates[m_bj], codes[m_bj], pos[m_bj]
                H, L, O, V = H[m_bj], L[m_bj], O[m_bj], V[m_bj]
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
            Oi = np.full((m, NBAR), np.nan)
            Vi = np.full((m, NBAR), np.nan)
            Hi[rr, pp] = H[a:b][sel_row]
            Li[rr, pp] = L[a:b][sel_row]
            Oi[rr, pp] = O[a:b][sel_row]
            Vi[rr, pp] = V[a:b][sel_row]
            real_codes = codes_all[sub_codes][real]

            ent = day_entropy(Vi)
            op = price_open.reindex(pd.MultiIndex.from_arrays(
                [np.full(len(real_codes), day), real_codes])).to_numpy(dtype=float)
            elas = day_elasticity(Hi, Li, Vi, op, surge_mult, amp_mode, Oi)

            pieces.append(pd.DataFrame({'trade_date': day, 'ts_code': real_codes,
                                        'Daily_ent': ent, 'Daily_elas': elas}))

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

    roll_mean_std('Daily_ent', 'fct_ent')
    roll_mean_std('Daily_elas', 'fct_elas')

    mends, _ = month_end_dates(all_dates)
    f = d[d['trade_date'].isin(set(mends))].copy()

    # 暗流涌动: 熵 (0~4) 与弹性 (~±1) 量纲不同, 先当月截面 z 再等权
    for c in ('fct_ent', 'fct_elas'):
        g = f.groupby('trade_date')[c]
        f[c + '_z'] = (f[c] - g.transform('mean')) / g.transform('std')
    f['fct_anliu'] = 0.5 * f['fct_ent_z'] + 0.5 * f['fct_elas_z']

    f = f.dropna(subset=FCT_COLS, how='all')
    log(f'月末截面: {len(f):,} 行 × {f["trade_date"].nunique()} 个月底')
    return f.set_index(['trade_date', 'ts_code']).sort_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--start', default=dl.START)
    ap.add_argument('--end', default=dl.END)
    ap.add_argument('--limit-days', type=int, default=None)
    ap.add_argument('--surge', choices=['2x', '1x'], default='2x',
                    help='"超过1倍"口径: 2x=v>2×mean5 (默认); 1x=v>mean5')
    ap.add_argument('--amp', choices=['day', 'minute'], default='day',
                    help='弹性幅度分母: day=当日开盘价(默认); minute=分钟开盘价')
    ap.add_argument('--exclude-bj', action='store_true')
    args = ap.parse_args()
    surge_mult = 2.0 if args.surge == '2x' else 1.0

    log('Step 1 日频层: 读取价格面板 (股票池 + 当日开盘价) ...')
    price = dl.load_price_panel(start=args.start, end=args.end, cols=['close'], verbose=True)
    all_dates = np.sort(price.index.get_level_values('trade_date').unique())
    by_date = {d: sub.index.get_level_values('ts_code')
               for d, sub in price.groupby(level='trade_date', sort=False)}

    log('Step 2 分钟层 → 日度层: 48 段熵 + 激增/普通时刻弹性 ...')
    daily = build_daily(args.start, args.end, by_date, surge_mult,
                        args.limit_days, args.exclude_bj, args.amp)

    log('Step 3 月度层: 个股自身 20 日均值/标准差 + 截面 z 合成 ...')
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
    if args.surge != '2x':
        tags.append(f'surge_{args.surge}')
    if args.amp != 'day':
        tags.append(f'amp_{args.amp}')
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
