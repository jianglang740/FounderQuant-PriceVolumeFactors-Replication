# -*- coding: utf-8 -*-
"""
“水中行舟”因子构建
==================
基于方正证券《个股成交额的市场跟随性与“水中行舟”因子——多因子选股系列研究之九》
(曹春晓、陈宗伟, 2023-02-15)。

数据: <仓库根目录>/行情数据/minute/1min/year=YYYY/month=MM.parquet  (唯一数据源)
      取数入口为 pull_minute_amount.py (项目规范第九条), 只保留连续竞价时段
      09:31..15:00 共 240 根 bar (剔除 09:30 开盘集合竞价与北交所盘后固定价格交易)。
      日频取 <仓库根目录>/行情数据/daily/year=YYYY.parquet (开盘价、收盘价、流通市值)。

流水线 (规范第十条 “分钟层 → 日度层 → 月度层” 三层结构):

  Step 1  分钟层
          取当日 240 根 bar 的收盘价 C 与成交额 A (元)。
          随波逐流侧: rel_i = C_i / 当日开盘价 − 1 (i = 0..239)
          孤雁出群侧: r_i = C_i / C_{i−1} − 1 (i = 1..239, 共 239 根分钟收益率)

  Step 2  日度层
          随波逐流:
            retday_d = 日收盘 / 日开盘 − 1              (日频数据直接给出)
            合理收益率 r20 = 该股 t 及过去 19 个交易日 retday 的算术均值
                              (个股自身交易日序列, 20 日全量才有效)
            高位成交额 = Σ_{rel_i > r20} A_i, 低位成交额 = Σ_{rel_i < r20} A_i
            高低额差 delta = 高位额 − 低位额
            hl = delta / 当日流通市值 circ_mv           (日频数据直接给出)
          孤雁出群:
            分钟市场分化度 = 全市场当日该分钟 r_i 的横截面标准差
            不分化时刻 = 分化度 < 当日各分钟分化度均值
            在“不分化时刻”上, 逐股成交额向量与其余股票做 Pearson 相关,
              日孤雁出群 gyan = 与其余股票 |ρ| 的均值

  Step 3  月度层
          随波逐流: 每月末取全局日历过去 20 个交易日的 hl 序列 (要求 20 日全量),
                    全市场两两 Spearman 相关, fct_suibo = 与其余股票 |ρ| 的均值
          孤雁出群: 个股自身过去 20 个交易日的日 gyan,
                    m_guyan = 均值, s_guyan = 标准差 (ddof=1),
                    fct_guyan = (m_guyan + s_guyan)/2
          合成:     fct_sxzh = (fct_guyan − fct_suibo)/2
                    (随波逐流越大越好、孤雁越大越差, 做差使合成值“越大越差”,
                     与研报合成因子 RankIC 为负一致)

  Step 4  月度因子前向填充(ffill)到日频, 与日频面板对齐 (无前视)

方向: 随波逐流正向; 月均/月稳/孤雁出群负向; 水中行舟负向。

运行:
  python factor_build_水中行舟.py                    # 全区间主口径 (约 20 分钟)
  python factor_build_水中行舟.py --limit-days 5     # 冒烟测试
  python factor_build_水中行舟.py --domain 238       # 敏感性: 剔除首末两根 (旧口径)
  python factor_build_水中行舟.py --exclude-bj       # 敏感性: 股票池剔除北交所
"""

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

# 显式把本目录加入 sys.path: 用 `python -I` 运行时不会自动加脚本目录, 同目录 import 会失败
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import data_loader as dl         # noqa: E402  日频面板 + 样本区间常量
import pull_minute_amount as mp  # noqa: E402  分钟频数据获取 (规范第九条统一入口)

t0 = time.time()


def log(msg):
    print(f'[{time.time() - t0:7.1f}s] {msg}', flush=True)


BASE = os.path.dirname(_HERE)                 # 因子资产/水中行舟因子/
FCT_OUT = os.path.join(BASE, 'fct_df.parquet')

NBAR = 240       # 连续竞价分钟数 (09:31..15:00)
WIN = 20         # 月度/日度窗口长度
# 以下三个下限是**工程护栏**, 研报未规定; 取旧复现口径, 用于保证横截面相关有意义
MIN_MOMENT_CNT = 20   # 该分钟至少有这么多只股票的有效收益率才计入分化度
MIN_NOTDIFF = 10      # 当日“不分化时刻”至少这么多分钟, 否则该日缺
MIN_ACTIVE = 30       # 当日参与 Pearson 的股票数下限, 否则该日缺

MINUTE_COLS = ['trade_date', 'ts_code', 'trade_time', 'close', 'amount']

FCT_COLS = ['fct_suibo', 'm_guyan', 's_guyan', 'fct_guyan', 'fct_sxzh']
DAILY_COLS = ['delta', 'hl', 'gyan']


# ---------------------------------------------------------------------------
# 通用: 按“个股自身序列”的滚动均值/标准差 (ddof=1), 窗口内需全部有效
# ---------------------------------------------------------------------------
def _roll_stats(values, codes, win):
    """values 已按 codes 分组连续排列; 返回 (rolling_mean, rolling_std_ddof1)。

    窗口含当日、向前共 win 个该股自身交易日; 窗口内有缺失 → NaN。
    与 pandas groupby.rolling(win).mean()/std() 数值等价, 但避免 6M 行的 groupby 开销。
    """
    values = np.asarray(values, dtype=float)
    codes = np.asarray(codes)
    n = len(values)
    mu = np.full(n, np.nan)
    sd = np.full(n, np.nan)
    if n == 0:
        return mu, sd
    bnd = np.flatnonzero(np.r_[True, codes[1:] != codes[:-1], True])
    for lo, hi in zip(bnd[:-1], bnd[1:]):
        L = hi - lo
        if L < win:
            continue
        seg = values[lo:hi]
        ok = np.isfinite(seg)
        s1 = np.concatenate(([0.0], np.cumsum(np.where(ok, seg, 0.0))))
        s2 = np.concatenate(([0.0], np.cumsum(np.where(ok, seg * seg, 0.0))))
        cc = np.concatenate(([0.0], np.cumsum(ok)))
        i = np.arange(win - 1, L)
        a = s1[i + 1] - s1[i + 1 - win]
        b = s2[i + 1] - s2[i + 1 - win]
        k = cc[i + 1] - cc[i + 1 - win]
        good = k == win
        m = np.where(good, a / win, np.nan)
        var = (b - a * a / win) / (win - 1.0)
        s = np.where(good, np.sqrt(np.maximum(var, 0.0)), np.nan)
        mu[lo + i] = m
        sd[lo + i] = s
    return mu, sd


# ---------------------------------------------------------------------------
# 日频层: 日内收益、合理收益率 r20、按日查表
# ---------------------------------------------------------------------------
def load_daily_layer(start, end):
    """读取日频面板, 计算 retday 与 r20, 返回 (面板, {日期: DataFrame[open,r20,circ_mv]})。"""
    p = dl.load_price_panel(start=start, end=end,
                            cols=['open', 'close', 'circ_mv'], verbose=False)
    p = p.reset_index().sort_values(['ts_code', 'trade_date']).reset_index(drop=True)
    p['retday'] = p['close'] / p['open'] - 1.0
    r20, _ = _roll_stats(p['retday'].to_numpy(), p['ts_code'].to_numpy(), WIN)
    p['r20'] = r20
    log(f'日频层: {len(p):,} 行, r20 有效 {int(np.isfinite(r20).sum()):,} 行')

    by_date = {d: sub.set_index('ts_code')[['open', 'r20', 'circ_mv']]
               for d, sub in p.groupby('trade_date', sort=False)}
    return p, by_date


# ---------------------------------------------------------------------------
# 分钟层 → 日度层: 单日双因子内核
# ---------------------------------------------------------------------------
def _daily_from_day(C, A, O, THR, CMV, in_daily, domain):
    """一个交易日的随波逐流 + 孤雁出群。

    C, A : (n, 240) 分钟收盘价 / 成交额
    O    : (n,) 当日开盘价; THR: (n,) 合理收益率; CMV: (n,) 流通市值(万元)
    in_daily: (n,) bool, 该股当日有日频记录(即真实交易, 排除分钟层的停牌零填充行)
    domain : 240 = 全日 240 根 (09:31-15:00); 238 = 剔除首末两根 (09:32-14:59, 旧口径)

    返回 (delta, hl, gyan), 均为 (n,)。
    """
    n = C.shape[0]

    # ---------------- 随波逐流: 相对开盘收益 → 高/低位成交额 ----------------
    with np.errstate(invalid='ignore', divide='ignore'):
        if domain == 240:
            rel = C[:, 0:240] / O[:, None] - 1.0
        else:
            rel = C[:, 1:239] / O[:, None] - 1.0
    Am = A[:, 0:240] if domain == 240 else A[:, 1:239]
    thr = THR[:, None]
    hi_amt = np.where(rel > thr, Am, 0.0).sum(axis=1)
    lo_amt = np.where(rel < thr, Am, 0.0).sum(axis=1)
    valid_hl = in_daily & np.isfinite(THR) & np.isfinite(O)
    delta = np.where(valid_hl, hi_amt - lo_amt, np.nan)
    with np.errstate(invalid='ignore', divide='ignore'):
        hl = np.where(np.isfinite(CMV) & (CMV != 0), delta / CMV, np.nan)

    # ---------------- 孤雁出群: 分钟分化度 → 不分化时刻 → Pearson ----------------
    with np.errstate(invalid='ignore', divide='ignore'):
        if domain == 240:
            r = C[:, 1:240] / C[:, 0:239] - 1.0      # 239 根: 09:32..15:00
        else:
            r = C[:, 1:239] / C[:, 0:238] - 1.0      # 238 根: 09:32..14:59
    M = A[:, 1:240] if domain == 240 else A[:, 1:239]
    r = np.where(in_daily[:, None], r, np.nan)       # 停牌零填充行不参与横截面

    finite = np.isfinite(r)
    cnt = finite.sum(axis=0)
    s1 = np.where(finite, r, 0.0).sum(axis=0)
    s2 = np.where(finite, r * r, 0.0).sum(axis=0)
    with np.errstate(invalid='ignore', divide='ignore'):
        var_m = np.maximum(s2 / cnt - (s1 / cnt) ** 2, 0.0)
    std_m = np.sqrt(np.where(cnt >= MIN_MOMENT_CNT, var_m, np.nan))

    gyan = np.full(n, np.nan)
    n_valid_min = int(np.isfinite(std_m).sum())
    if n_valid_min >= 30:
        notdiff = np.isfinite(std_m) & (std_m < np.nanmean(std_m))
        if int(notdiff.sum()) >= MIN_NOTDIFF:
            Mt = M[:, notdiff]
            valid = in_daily & np.isfinite(Mt).all(axis=1)
            rs = np.full(n, np.nan)
            if valid.any():
                rs[valid] = Mt[valid].std(axis=1)
            active = valid & (rs > 0)
            N = int(active.sum())
            if N >= MIN_ACTIVE:
                X = Mt[active].astype(np.float64)
                Xc = X - X.mean(axis=1, keepdims=True)
                ss = np.sqrt((Xc * Xc).sum(axis=1))
                Xz = Xc / ss[:, None]
                corr = Xz @ Xz.T                     # Pearson (行标准化后内积)
                np.fill_diagonal(corr, 0.0)
                np.abs(corr, out=corr)
                gyan[np.flatnonzero(active)] = corr.sum(axis=1) / (N - 1)
    return delta, hl, gyan


def build_daily_panel(start, end, by_date, domain, limit_days=None, exclude_bj=False):
    """遍历月份文件, 逐交易日构建日度面板 (index=(trade_date, ts_code))。"""
    pieces = []
    n_days = 0
    t_begin, t_end = pd.Timestamp(start), pd.Timestamp(end)
    for y, m, path in mp.iter_minute_months(start, end):
        minute = mp.load_minute_month(y, m, cols=MINUTE_COLS)
        minute = minute[(minute['trade_date'] >= t_begin) & (minute['trade_date'] < t_end)]
        if exclude_bj:
            minute = minute[~minute['ts_code'].str.endswith('.BJ')]
        if minute.empty:
            continue

        ids_all, codes_all = pd.factorize(minute['ts_code'], sort=True)
        codes_all = codes_all.to_numpy()
        dates_arr = minute['trade_date'].to_numpy()
        close_arr = minute['close'].to_numpy(dtype=float)
        amt_arr = minute['amount'].to_numpy(dtype=float)
        bnd = np.concatenate(([0], np.flatnonzero(dates_arr[1:] != dates_arr[:-1]) + 1,
                              [len(dates_arr)]))

        for i in range(len(bnd) - 1):
            a, b = int(bnd[i]), int(bnd[i + 1])
            sub_codes, sub_ids = np.unique(ids_all[a:b], return_inverse=True)
            starts = np.concatenate(([0], np.flatnonzero(np.diff(sub_ids) != 0) + 1))
            lengths = np.diff(np.append(starts, len(sub_ids)))
            posn = np.arange(len(sub_ids)) - np.repeat(starts, lengths)
            if len(sub_ids) and posn.max() >= NBAR:
                raise ValueError(f'单只股票单日 bar 数超过 {NBAR}: {posn.max() + 1}')

            codes = codes_all[sub_codes]
            day = pd.Timestamp(dates_arr[a])
            dm = by_date.get(day)
            if dm is None:
                continue
            O = dm['open'].reindex(codes).to_numpy(dtype=float)
            THR = dm['r20'].reindex(codes).to_numpy(dtype=float)
            CMV = dm['circ_mv'].reindex(codes).to_numpy(dtype=float)
            in_daily = np.isfinite(O)

            C = np.full((len(codes), NBAR), np.nan)
            A = np.zeros((len(codes), NBAR))
            C[sub_ids, posn] = close_arr[a:b]
            A[sub_ids, posn] = amt_arr[a:b]

            delta, hl, gyan = _daily_from_day(C, A, O, THR, CMV, in_daily, domain)
            pieces.append(pd.DataFrame({'trade_date': day, 'ts_code': codes,
                                        'delta': delta, 'hl': hl, 'gyan': gyan}))
            n_days += 1
            if limit_days and n_days >= limit_days:
                break
        log(f'{y}-{m:02d}: 累计 {n_days} 个交易日, 日度行数 {sum(len(p) for p in pieces):,}')
        if limit_days and n_days >= limit_days:
            break

    daily = pd.concat(pieces, ignore_index=True)
    n_all = len(daily)
    # 规范第十条: 该日全部日度列皆空才删这一行
    daily = daily.dropna(subset=DAILY_COLS, how='all')
    daily = daily.set_index(['trade_date', 'ts_code']).sort_index()
    log(f'日度面板: {len(daily):,} 行 (原始 {n_all:,}, 删 {n_all - len(daily):,} 行)')
    return daily


# ---------------------------------------------------------------------------
# 月度层
# ---------------------------------------------------------------------------
def month_end_dates(all_dates):
    dates = pd.Index(pd.to_datetime(all_dates)).sort_values()
    return pd.Series(dates, index=dates).groupby(dates.to_period('M')).max().to_numpy(), dates


def build_suibo_monthly(daily, all_dates, win=WIN):
    """月末随波逐流: 全局日历过去 win 日 hl 序列的两两 Spearman |ρ| 均值。"""
    hl = daily.dropna(subset=['hl']).reset_index()[['trade_date', 'ts_code', 'hl']]
    by_date = {d: g.set_index('ts_code')['hl'] for d, g in hl.groupby('trade_date', sort=False)}
    mends, dates = month_end_dates(all_dates)

    rows = []
    for M in mends:
        w = dates[dates <= M][-win:]
        frames = [by_date[d] for d in w if d in by_date]
        if len(frames) < win:
            continue
        pv = pd.concat(frames, axis=1)
        pv.columns = [d for d in w if d in by_date]
        comp = pv.dropna(how='any')
        N = comp.shape[0]
        if N < 20:
            continue
        R = comp.rank(axis=1).to_numpy(dtype=np.float64)          # 平均秩, 处理并列
        Rc = R - R.mean(axis=1, keepdims=True)
        A = Rc @ Rc.T
        ss = np.sqrt(np.diag(A))
        # 剔除 20 日 hl 完全不变(排秩后零方差)的股票: 否则该股与其他股票的相关系数无定义,
        # 0/0=NaN 会沿行/列传播, 使整个月的截面全部变成 NaN (2024-06-28 的 002435.SZ 即此类)。
        ok = ss > 0
        if ok.sum() < 20:
            continue
        comp = comp[ok]
        N = int(ok.sum())
        Rc = Rc[ok]
        A = Rc @ Rc.T
        ss = np.sqrt(np.diag(A))
        with np.errstate(invalid='ignore', divide='ignore'):
            corr = A / np.outer(ss, ss)
        np.fill_diagonal(corr, 0.0)
        np.abs(corr, out=corr)
        val = corr.sum(axis=1) / (N - 1)
        rows.append(pd.DataFrame({'trade_date': M, 'ts_code': comp.index, 'fct_suibo': val}))
        log(f'  随波逐流 {pd.Timestamp(M).date()}: 全量股票 {N}')

    if not rows:
        empty_idx = pd.MultiIndex.from_arrays([[], []], names=['trade_date', 'ts_code'])
        return pd.DataFrame({'fct_suibo': pd.Series(dtype=float)}, index=empty_idx)
    fct = pd.concat(rows, ignore_index=True)
    return fct.set_index(['trade_date', 'ts_code']).sort_index()


def build_guyan_monthly(daily, all_dates, win=WIN):
    """月末孤雁: 个股自身过去 win 日 gyan 的均值/标准差, 等权合成。"""
    g = daily.dropna(subset=['gyan']).reset_index()[['trade_date', 'ts_code', 'gyan']]
    g = g.sort_values(['ts_code', 'trade_date']).reset_index(drop=True)
    mu, sd = _roll_stats(g['gyan'].to_numpy(), g['ts_code'].to_numpy(), win)
    g['m_guyan'] = mu
    g['s_guyan'] = sd
    mends, _ = month_end_dates(all_dates)
    f = g[g['trade_date'].isin(set(mends))].copy()
    f['fct_guyan'] = (f['m_guyan'] + f['s_guyan']) / 2.0
    f = f.dropna(subset=['m_guyan', 's_guyan'])
    log(f'  孤雁出群月度值: {len(f):,} 行')
    return f.set_index(['trade_date', 'ts_code']).sort_index()[
        ['m_guyan', 's_guyan', 'fct_guyan']]


def build_monthly(daily, all_dates):
    suibo = build_suibo_monthly(daily, all_dates)
    guyan = build_guyan_monthly(daily, all_dates)
    fct = suibo.join(guyan, how='outer').sort_index()
    fct['fct_sxzh'] = (fct['fct_guyan'] - fct['fct_suibo']) / 2.0
    return fct[FCT_COLS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--start', default=dl.START)
    ap.add_argument('--end', default=dl.END)
    ap.add_argument('--limit-days', type=int, default=None, help='只跑前 N 个交易日(冒烟测试)')
    ap.add_argument('--domain', type=int, choices=[238, 240], default=240,
                    help='日内域: 240=09:31-15:00(研报字面, 默认); 238=09:32-14:59(旧复现口径, 敏感性)')
    ap.add_argument('--exclude-bj', action='store_true',
                    help='股票池剔除北交所 (.BJ); 研报样本期 2013-2023 尚无北交所')
    args = ap.parse_args()

    log('Step 1 日频层: 日内收益 / 合理收益率 r20 ...')
    price, by_date = load_daily_layer(args.start, args.end)
    all_dates = np.sort(price['trade_date'].unique())

    log('Step 2 分钟层 → 日度层: 随波逐流高低额差 + 孤雁出群 ...')
    daily = build_daily_panel(args.start, args.end, by_date, args.domain,
                              args.limit_days, args.exclude_bj)

    log('Step 3 月度层: 截面 Spearman + 自身 20 日滚动 ...')
    fct = build_monthly(daily, all_dates)
    log(f'月度因子面板: {len(fct):,} 行 (月底 × 股票)')

    # Step 4: 对齐日频面板并前向填充(无前视)
    price_index = pd.MultiIndex.from_frame(price[['trade_date', 'ts_code']])
    price_index = price_index.set_names(['trade_date', 'ts_code']).sort_values()
    fct_full = fct.reindex(price_index).groupby(level='ts_code', sort=False).ffill()
    fct_full = fct_full.reindex(price_index)

    # ---- 输出路径: 冒烟/非默认口径绝不覆盖正式产物 ----
    out_path = FCT_OUT
    tags = []
    if args.limit_days:
        tags.append(f'smoke_{args.limit_days}d')
    if args.domain != 240:
        tags.append(f'domain_{args.domain}')
    if args.exclude_bj:
        tags.append('exclude_bj')
    if tags:
        out_path = os.path.join(BASE, 'fct_df.' + '.'.join(tags) + '.parquet')
        log(f'⚠️ 非默认口径: 不覆盖正式产物, 改写 {out_path}')
    tmp = out_path + '.tmp'
    fct_full.to_parquet(tmp)
    os.replace(tmp, out_path)          # 原子替换: 中途崩溃不会留下半个 parquet
    log(f'已保存 {out_path}: {fct_full.shape}, 非 NaN 占比 {fct_full.notna().mean().mean():.4f}')

    # ---- 报告用的诊断统计 ----
    print(f'\n日度行数 {len(daily):,}; 月度行数 {len(fct):,}')
    print('日度列非空占比:'); print(daily[DAILY_COLS].notna().mean().round(4).to_string())
    print('\n月度列非空占比:'); print(fct.notna().mean().round(4).to_string())
    mm = fct.dropna(subset=['fct_suibo', 'fct_guyan'])
    print(f'\n两子因子月度同截面重合 {len(mm):,} 行, Pearson 相关 '
          f'{mm["fct_suibo"].corr(mm["fct_guyan"]):.4f}')
    if len(fct):
        last_d = fct.index.get_level_values('trade_date').max()
        print(f'\n=== 最后一个月底({pd.Timestamp(last_d).date()}) 因子截面统计 ===')
        print(fct.loc[last_d].describe().loc[['mean', 'std', 'count']].T.round(6).to_string())


if __name__ == '__main__':
    main()
