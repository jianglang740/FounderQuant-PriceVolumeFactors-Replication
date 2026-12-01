# -*- coding: utf-8 -*-
"""
“协同效应”因子构建
==================
基于方正证券《日内协同股票性价比度量与"协同效应"因子构建——多因子选股系列研究之十六》
(曹春晓, 2024-03-19)。

数据: <仓库根目录>/行情数据/minute/1min/year=YYYY/month=MM.parquet
      + 行情数据/daily (前一交易日收盘价, 用于符号为零时的回退)

流水线 (规范第十条 分钟层 → 日度层 → 月度层):

  子因子 A: 成交量协同
    Step 1  每分钟幂: 20 个价格 (O,H,L,C of t-4..t) 的均值 mean 与标准差 std,
            收盘价高于 mean+std 记 +1、低于 mean-std 记 -1、其间记 0
    Step 2  每分钟的个股成交量占比 s_k = v_k / 全市场该分钟成交量合计
            协同成交量 co_k = 同状态股票 (剔除自身) 的成交量占比之和
            日成交量协同 Daily_vs = 当日 s 与 co 的 Pearson 相关系数
  子因子 B: 协同价差
    Step 1  每分钟三个符号:
              s1 = sign(C_t / C_{t-1} - 1)
              s2 = sign(r_t - r5_{t-5..t-1})   (当前 1 分钟收益相对前 5 分钟的边际变化)
              s3 = sign(v_t - mean(v_{t-5..t-1}))
            符号为零时依次用 sign(C_t - mean(C_{t-5..t-1}))、sign(C_t - 前一日收盘) 回退
    Step 2  两只股票在某一分钟只要 s1/s2/s3 任意一项相同, 记 1 次协同;
            全日求和得协同次数 (pairs)
    Step 3  每只股票取当日协同次数最多的 30 只作为协同股票,
            日协同价差 Daily_ps = 个股当日收益率 - 这 30 只股票的平均当日收益率
  月度层 (每月末, 个股自身过去 20 个交易日):
    fct_vs_mean/std/vs = 20 日均值/标准差/等权
    fct_ps_mean/std/ps = 同上
    fct_xty = 0.5·z(vs) + 0.5·z(ps)      (两列量纲不同, 先当月截面 z)
  Step 4  月度因子按个股前向填充(ffill)到日频面板 (无前视)

口径与实现说明:
  * 状态窗口与勇攀高峰一致: 回看 4 分钟, 参与日度协方差的分钟为位置 4..236。
  * 协同次数是 O(N²) 的两两比较。本文先按三个符号的**逐个同号次数之和**做一次矩阵化打分筛选
    (9 次 one-hot 矩阵乘), 再对被选中的候选对用"任一相同"的并集口径**精确重算**并取前 30。
    筛选用 60 个候选, 最终取并集次数的前 30。
  * 符号为零的回退顺序严格按研报: 过去 5 分钟均价 → 前一日收盘。
  * 当日收益 = 15:00 收盘 / 前一日收盘 - 1 (未复权, 与分钟价同口径)。
  * 因子整体为**负向**: 与协同股票越同步 (成交量协同高) / 相对协同股票的超额越高, 未来收益越低。

运行:
  python factor_build_协同效应.py
  python factor_build_协同效应.py --limit-days 5     # 冒烟测试 (另存)
  python factor_build_协同效应.py --exclude-bj       # 敏感性: 剔除北交所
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
VT = np.arange(4, 237)        # 成交量协同的有效分钟 (位置)
S_LO, S_HI = 6, 239           # 协同价差符号的有效分钟

MINUTE_COLS = ['trade_date', 'ts_code', 'trade_time', 'open', 'high', 'low', 'close', 'vol']

FCT_COLS = ['fct_vs_mean', 'fct_vs_std', 'fct_vs',
            'fct_ps_mean', 'fct_ps_std', 'fct_ps', 'fct_xty']
DAILY_COLS = ['Daily_vs', 'Daily_ps']

POS_OF = np.full(24 * 60, -1, dtype=np.int16)
POS_OF[571:691] = np.arange(120)               # 09:31..11:30 → 0..119
POS_OF[781:901] = np.arange(120, 240)          # 13:01..15:00 → 120..239


# ---------------------------------------------------------------------------
# 子因子 A: 成交量协同
# ---------------------------------------------------------------------------
def day_vs(O, H, L, C, V):
    n = C.shape[0]
    m = VT.size
    m1 = np.zeros((n, m))
    mx = np.full((n, m), -np.inf)
    mn = np.full((n, m), np.inf)
    for k in range(5):
        for X in (O, H, L, C):
            A = X[:, VT - k]
            m1 += A
            np.maximum(mx, A, out=mx)
            np.minimum(mn, A, out=mn)
    mu = m1 / 20.0
    ss = np.zeros((n, m))
    for k in range(5):
        for X in (O, H, L, C):
            d = X[:, VT - k] - mu
            ss += d * d
    sd = np.sqrt(ss / 19.0)
    sd = np.where(mx == mn, 0.0, sd)
    with np.errstate(divide='ignore', invalid='ignore'):
        Ct = C[:, VT]
        state = np.where(Ct > mu + sd, 1, np.where(Ct < mu - sd, -1, 0)).astype(np.int8)
        Vt = V[:, VT]
        Vmkt = np.nansum(V[:, VT], axis=0)
        share = Vt / Vmkt[None, :]

    # 同状态 (剔除自身) 的占比之和
    co = np.full((n, m), np.nan)
    for g in (-1, 0, 1):
        grp = np.where(state == g, share, 0.0)
        gs = np.nansum(grp, axis=0)                 # (m,)
        co = np.where(state == g, gs[None, :] - np.where(np.isfinite(share), share, 0.0), co)

    ok = np.isfinite(share) & np.isfinite(co)
    share0 = np.where(ok, share, np.nan)
    co0 = np.where(ok, co, np.nan)
    cnt = ok.sum(axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        ms = np.nanmean(share0, axis=1)
        mc = np.nanmean(co0, axis=1)
        ds = share0 - ms[:, None]
        dc = co0 - mc[:, None]
        cov = np.nansum(ds * dc, axis=1)
        vs_ = np.nansum(ds * ds, axis=1)
        vc_ = np.nansum(dc * dc, axis=1)
        corr = cov / np.sqrt(vs_ * vc_)
    corr = np.where((cnt >= 10) & (vs_ > 0) & (vc_ > 0), corr, np.nan)
    return corr


# ---------------------------------------------------------------------------
# 子因子 B: 协同价差
# ---------------------------------------------------------------------------
def _signs(C, V, prev_close):
    n = C.shape[0]
    S = np.full((3, n, NBAR), 127, dtype=np.int8)     # 127 = 无效
    with np.errstate(divide='ignore', invalid='ignore'):
        r1 = np.full((n, NBAR), np.nan)
        r1[:, 1:] = C[:, 1:] / C[:, :-1] - 1.0
        r5p = np.full((n, NBAR), np.nan)
        r5p[:, 6:] = C[:, 5:-1] / C[:, :-6] - 1.0
        m5v = np.full((n, NBAR), np.nan)
        sw = np.lib.stride_tricks.sliding_window_view(V, 5, axis=1)
        m5v[:, 5:] = sw.mean(axis=2)[:, :NBAR - 5]
        m5c = np.full((n, NBAR), np.nan)
        swc = np.lib.stride_tricks.sliding_window_view(C, 5, axis=1)
        m5c[:, 5:] = swc.mean(axis=2)[:, :NBAR - 5]
        s1 = np.sign(r1)
        s2 = np.sign(r1 - r5p)
        s3 = np.sign(V - m5v)
        # 零回退: C_t vs 过去 5 分钟均收盘价 → 前一日收盘
        z = (s1 == 0) & np.isfinite(s1)
        s1 = np.where(z, np.sign(C - m5c), s1)
        s1 = np.where((s1 == 0) & np.isfinite(s1), np.sign(C - prev_close[:, None]), s1)
        for k, s in enumerate((s1, s2, s3)):
            ok = np.isfinite(s)
            S[k] = np.where(ok, s, 127).astype(np.int8)
    return S


def day_ps(C, V, prev_close, ret_d, K=60, TOP=30):
    """协同价差: 打分筛候选 → 精确并集次数 → 前 30 只 → 日超额收益。"""
    n = C.shape[0]
    S = _signs(C, V, prev_close)
    valid = S != 127
    # 打分: 三个符号"逐个同号"的次数之和 (one-hot 矩阵乘)
    score = np.zeros((n, n), dtype=np.float32)
    for k in range(3):
        Sk = S[k]
        for g in (-1, 0, 1):
            I = ((Sk == g) & valid[k]).astype(np.float32)
            score += I @ I.T
    np.fill_diagonal(score, -1.0)
    if n <= K:
        cand = np.argsort(-score, axis=1)[:, :min(K, n - 1)]
    else:
        part = np.argpartition(-score, K, axis=1)[:, :K]
        order = np.argsort(-np.take_along_axis(score, part, axis=1), axis=1)
        cand = np.take_along_axis(part, order, axis=1)
    # 精确并集: 分块
    out = np.full(n, np.nan)
    B = 200
    for a in range(0, n, B):
        b = min(n, a + B)
        idx = np.arange(a, b)
        cc = cand[idx]                                  # (b-a, K)
        # 并集: "任意一项相同" = 三个符号逐个比较后取布尔或
        eqs = []
        for k in range(3):
            sk = S[k, idx][:, None, :]
            sc = S[k][cc]
            vv = valid[k, idx][:, None, :] & valid[k][cc]
            eqs.append((sk == sc) & vv)
        union = eqs[0] | eqs[1] | eqs[2]
        cnt = union.sum(axis=2)                         # (B,K)
        ordc = np.argsort(-cnt, axis=1)[:, :TOP]
        for j, i in enumerate(idx):
            sel = cc[j][ordc[j]]
            r = ret_d[sel]
            r = r[np.isfinite(r)]
            if r.size:
                out[i] = ret_d[i] - r.mean()
    return out


def build_daily(start, end, by_date, limit_days=None, exclude_bj=False):
    pieces = []
    n_days = 0
    t_begin, t_end = pd.Timestamp(start), pd.Timestamp(end)
    # 前一交易日收盘价: 起点往前多取 40 天, 否则样本首日全部缺失
    _pc_start = (pd.Timestamp(start) - pd.Timedelta(days=40)).strftime('%Y-%m-%d')
    prev_close = dl.load_price_panel(start=_pc_start, end=end, cols=['close'], verbose=False)['close']
    prev_close = prev_close.groupby(level='ts_code').shift(1)
    for y, mo, path in mp.iter_minute_months(start, end):
        df = pd.read_parquet(path, columns=MINUTE_COLS)
        hm = (df['trade_time'].dt.hour * 60 + df['trade_time'].dt.minute).to_numpy()
        pos_all = POS_OF[hm]
        keep = pos_all >= 0
        dates = df['trade_date'].to_numpy()[keep]
        codes = df['ts_code'].to_numpy()[keep]
        pos = pos_all[keep]
        O = df['open'].to_numpy(dtype=float)[keep]
        H = df['high'].to_numpy(dtype=float)[keep]
        L = df['low'].to_numpy(dtype=float)[keep]
        C = df['close'].to_numpy(dtype=float)[keep]
        V = df['vol'].to_numpy(dtype=float)[keep]
        del df, hm, pos_all, keep

        in_range = (dates >= t_begin) & (dates < t_end)
        if not in_range.all():
            dates, codes, pos = dates[in_range], codes[in_range], pos[in_range]
            O, H, L, C, V = O[in_range], H[in_range], L[in_range], C[in_range], V[in_range]
        if exclude_bj:
            m_bj = np.array([not c.endswith('.BJ') for c in codes]) if len(codes) else np.array([],
                                                                                                bool)
            if not m_bj.all():
                dates, codes, pos = dates[m_bj], codes[m_bj], pos[m_bj]
                O, H, L, C, V = O[m_bj], H[m_bj], L[m_bj], C[m_bj], V[m_bj]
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
            rc = codes_all[sub_codes][real]

            Oi = np.full((m, NBAR), np.nan)
            Hi = np.full((m, NBAR), np.nan)
            Li = np.full((m, NBAR), np.nan)
            Ci = np.full((m, NBAR), np.nan)
            Vi = np.full((m, NBAR), np.nan)
            Oi[rr, pp] = O[a:b][sel_row]
            Hi[rr, pp] = H[a:b][sel_row]
            Li[rr, pp] = L[a:b][sel_row]
            Ci[rr, pp] = C[a:b][sel_row]
            Vi[rr, pp] = V[a:b][sel_row]

            vs = day_vs(Oi, Hi, Li, Ci, Vi)

            pc = prev_close.reindex(pd.MultiIndex.from_arrays(
                [np.full(len(rc), day), rc])).to_numpy(dtype=float)
            with np.errstate(divide='ignore', invalid='ignore'):
                ret_d = Ci[:, NBAR - 1] / pc - 1.0
            ps = day_ps(Ci, Vi, pc, ret_d)

            pieces.append(pd.DataFrame({'trade_date': day, 'ts_code': rc,
                                        'Daily_vs': vs, 'Daily_ps': ps}))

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

    roll_mean_std('Daily_vs', 'fct_vs')
    roll_mean_std('Daily_ps', 'fct_ps')

    mends, _ = month_end_dates(all_dates)
    f = d[d['trade_date'].isin(set(mends))].copy()
    for c in ('fct_vs', 'fct_ps'):
        g = f.groupby('trade_date')[c]
        f[c + '_z'] = (f[c] - g.transform('mean')) / g.transform('std')
    f['fct_xty'] = 0.5 * f['fct_vs_z'] + 0.5 * f['fct_ps_z']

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

    log('Step 2 分钟层 → 日度层: 成交量协同 + 协同价差 ...')
    daily = build_daily(args.start, args.end, by_date, args.limit_days, args.exclude_bj)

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
