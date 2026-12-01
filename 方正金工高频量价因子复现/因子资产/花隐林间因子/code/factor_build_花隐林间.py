# -*- coding: utf-8 -*-
"""
“花隐林间”因子构建
==================
基于方正证券《推动个股价格变化的因素分解与“花隐林间”因子——多因子选股系列研究之十》
(曹春晓、陈宗伟, 2023-03-27)。

数据: <仓库根目录>/行情数据/minute/1min/year=YYYY/month=MM.parquet  (唯一数据源)
      取数入口为 pull_minute_amount.py (项目规范第九条), 只保留连续竞价时段
      09:31..15:00 共 240 根 bar (剔除 09:30 开盘集合竞价与北交所盘后固定价格交易)。
      日频取 <仓库根目录>/行情数据/daily/year=YYYY.parquet (只用来界定“当日真实交易”的股票池)。

流水线 (规范第十条 “分钟层 → 日度层 → 月度层” 三层结构):

  Step 1  分钟层 (逐股逐日, 240 根 bar)
          r_t   = C_t / C_{t−1} − 1                 (t = 2..240, 第 1 根无前值)
          ΔV_t  = V_t − V_{t−1},  V_0 := 0

  Step 2  日度层 (当日全市场截面, 只用当日数据)
          对第 6..240 分钟 (N = 235) 做带截距 OLS:
              r_t = α + β0 ΔV_t + β1 ΔV_{t−1} + … + β5 ΔV_{t−5} + ε_t
          7 参数, df_res = 235 − 7 = 228。
            t-intercept = t(α)
            t0..t5      = 6 个 ΔV 系数的 t 值 (t0 为同期)
            F-all       = 对 t1..t5 的联合约束检验 F(5,228) (reduced = [1, ΔV_t])
          日朝没晨雾 Daily_chao = std(t1, t2, t3, t4, t5)      (剔除同期 t0)
          日午蔽古木 Daily_wu   = −|t-intercept|  若 F-all < 当日截面均值
                                 +|t-intercept|  否则                (“球队硬币”式翻转)
          日 t 截距  Daily_tint = t-intercept                 (夜眠霜路的输入)

  Step 3  月度层 (每月末)
          朝没晨雾 = 个股自身过去 20 个交易日 Daily_chao 的均值
          午蔽古木 = 个股自身过去 20 个交易日 Daily_wu   的均值
          夜眠霜路 = 取全局日历末 20 个交易日, 对 20 日齐全的股票,
                     以 z 标准化后的 20 日 Daily_tint 序列做全截面 Pearson 相关,
                     因子值 = 与其余股票 |ρ| 的均值 (剔除零方差股票)
          花隐林间 = (z(朝没) + z(午蔽) − z(夜眠)) / 3   (当月截面 z-score, 夜眠反向)

  Step 4  月度因子按个股前向填充(ffill)到日频面板, 与日频索引对齐 (无前视)

方向: 朝没晨雾负向、午蔽古木负向、夜眠霜路正向、花隐林间负向。

运行:
  python factor_build_花隐林间.py                    # 全区间主口径
  python factor_build_花隐林间.py --limit-days 5     # 冒烟测试 (另存, 不覆盖正式产物)
  python factor_build_花隐林间.py --f-mode full      # 敏感性: 用整回归 F(6,228)
  python factor_build_花隐林间.py --exclude-bj       # 敏感性: 股票池剔除北交所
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


BASE = os.path.dirname(_HERE)                 # 因子资产/花隐林间因子/
FCT_OUT = os.path.join(BASE, 'fct_df.parquet')

NBAR = 240       # 连续竞价分钟数 (09:31..15:00)
WIN = 20         # 日度 → 月度的窗口长度
N_LAG = 5        # 滞后阶数 (t−1..t−5)
DF_RES = 235 - 7  # 回归残差自由度

MINUTE_COLS = ['trade_date', 'ts_code', 'trade_time', 'close', 'vol']

FCT_COLS = ['fct_chao', 'fct_wu', 'fct_ye', 'fct_huayin']
DAILY_COLS = ['Daily_chao', 'Daily_wu', 'Daily_tint']


# ---------------------------------------------------------------------------
# 日度 OLS 核: V/C (n, 240) → (tint, chao, F)
# ---------------------------------------------------------------------------
def day_reg_metrics(V, C, f_mode='reduced'):
    """对每个股票-日做一次 OLS, 返回截距 t 值、滞后系数 t 值标准差、F 统计量。

    V, C : (n, 240) 分钟成交量 / 收盘价 (float64, 无缺失)
    正规方程一次求出 7 个系数、RSS 与各系数 t 值, 无逐日 lstsq 循环。
    """
    n, T = V.shape
    r = np.empty_like(C)
    r[:, 0] = np.nan
    r[:, 1:] = C[:, 1:] / C[:, :-1] - 1.0
    dv = np.empty_like(V)
    dv[:, 0] = V[:, 0]                     # V_0 := 0 → ΔV_1 = V_1
    dv[:, 1:] = V[:, 1:] - V[:, :-1]

    y = r[:, 5:]                           # 第 6~240 分钟, N = 235
    cols = [np.ones((n, T - 5))]
    for k in range(6):                     # k=0 同期 ΔV_t ... k=5 ΔV_{t−5}
        cols.append(dv[:, 5 - k:T - k])
    X = np.stack(cols, axis=2)             # (n, 235, 7)

    XtX = np.matmul(X.transpose(0, 2, 1), X)      # 批量正规方程, 走 BLAS
    Xty = np.einsum('nsi,ns->ni', X, y)
    yty = np.einsum('ns,ns->n', y, y)
    inv = np.linalg.pinv(XtX)
    beta = np.einsum('nij,nj->ni', inv, Xty)
    rss = np.maximum(yty - np.einsum('ni,ni->n', beta, Xty), 0.0)
    # 数值退化的股票-日: 残差平方和已降到浮点噪声级 (相对总平方和 < 1e-12),
    # 包括全日价格不变(yty = rss = 0)、成交极稀薄而“精确拟合”的情形。
    # 此时系数 t 值与 F 值在数学上无定义; 若按 rss≈0 直接求 se 会放大成 1e150 级伪值,
    # 伪 F 值再进入“当日截面 F 均值”, 会把当日全部股票的翻转方向一次性污染。
    # 统一置 0: 该日无可识别的滞后结构信息, 与 se = 0 时的既有处理一致。
    degen = rss <= 1e-12 * yty
    sig2 = rss / DF_RES
    diag = np.einsum('nii->ni', inv)
    se = np.sqrt(np.maximum(sig2, 1e-300)[:, None] * np.maximum(diag, 0.0))
    with np.errstate(divide='ignore', invalid='ignore'):
        tstat = np.where(se > 0, beta / se, 0.0)
    tstat[degen] = 0.0

    if f_mode == 'reduced':
        # 仅 [1, ΔV_t] 的约束模型 → (RSS_r − RSS_f)/5 ÷ (RSS_f/228) ~ F(5, 228)
        Xr = X[:, :, :2]
        XrX = np.matmul(Xr.transpose(0, 2, 1), Xr)
        Xry = np.einsum('nsi,ns->ni', Xr, y)
        invr = np.linalg.pinv(XrX)
        betar = np.einsum('nij,nj->ni', invr, Xry)
        rss_r = np.maximum(yty - np.einsum('ni,ni->n', betar, Xry), 0.0)
        with np.errstate(divide='ignore', invalid='ignore'):
            F = ((rss_r - rss) / 5.0) / (rss / DF_RES + 1e-300)
    else:
        # 敏感性口径: 整回归 F(6, 228)
        with np.errstate(divide='ignore', invalid='ignore'):
            F = ((yty - rss) / 6.0) / (rss / DF_RES + 1e-300)

    F[degen] = 0.0                         # 同上: 退化的股票-日不参与 F 均值
    chao = np.std(tstat[:, 2:7], axis=1)   # std(t1..t5), 剔除同期 t0
    return tstat[:, 0], chao, F


# ---------------------------------------------------------------------------
# 分钟层 → 日度层: 逐交易日
# ---------------------------------------------------------------------------
def build_daily_panel(start, end, by_date, f_mode='reduced',
                      limit_days=None, exclude_bj=False):
    """遍历月份文件, 逐交易日构建日度面板 (index=(trade_date, ts_code))。

    by_date : {交易日: 当日日频面板的 ts_code Index} —— 用来界定“当日真实交易”的股票,
              排除分钟层对停牌日的满 240 档零量填充行。
    """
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
        vol_arr = minute['vol'].to_numpy(dtype=float)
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
            # 当日真实交易 = 日频面板有记录 (分钟层停牌日为满 240 档零量填充)
            in_daily = dm.get_indexer(codes) >= 0

            C = np.full((len(codes), NBAR), np.nan)
            V = np.full((len(codes), NBAR), np.nan)
            C[sub_ids, posn] = close_arr[a:b]
            V[sub_ids, posn] = vol_arr[a:b]

            valid = in_daily & np.isfinite(C).all(axis=1) & np.isfinite(V).all(axis=1)
            tint = np.full(len(codes), np.nan)
            chao = np.full(len(codes), np.nan)
            F = np.full(len(codes), np.nan)
            if valid.any():
                ti, ch, ff = day_reg_metrics(V[valid], C[valid], f_mode)
                tint[valid], chao[valid], F[valid] = ti, ch, ff

                # 当日截面 F 均值 (只用当日数据) → 翻转
                fmean = np.nanmean(F[valid])
                abst = np.abs(tint[valid])
                wu = np.full(len(codes), np.nan)
                wu[valid] = np.where(ff < fmean, -abst, abst)
            else:
                wu = np.full(len(codes), np.nan)

            pieces.append(pd.DataFrame({'trade_date': day, 'ts_code': codes,
                                        'Daily_chao': chao, 'Daily_wu': wu,
                                        'Daily_tint': tint}))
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
# 通用: 按“个股自身交易日序列”的滚动均值, 窗口内需全部有效
# ---------------------------------------------------------------------------
def _roll_mean(values, codes, win):
    """values 已按 codes 分组连续排列; 返回窗口含当日、向前共 win 个交易日的均值。

    与 pandas groupby.rolling(win).mean() 数值等价, 但避免 6M 行的 groupby 开销。
    窗口和用逐窗卷积(局部求和)而非累积和相减: 累积和相减在序列中途出现极大值时
    会因灾难性抵消把此后所有窗口的均值抹成 0 (实测 1e147 量级的退化日即触发)。
    """
    values = np.asarray(values, dtype=float)
    codes = np.asarray(codes)
    n = len(values)
    mu = np.full(n, np.nan)
    if n == 0:
        return mu
    bnd = np.flatnonzero(np.r_[True, codes[1:] != codes[:-1], True])
    w = np.ones(win)
    for lo, hi in zip(bnd[:-1], bnd[1:]):
        if hi - lo < win:
            continue
        seg = values[lo:hi]
        ok = np.isfinite(seg)
        s = np.convolve(np.where(ok, seg, 0.0), w, mode='valid')
        k = np.convolve(ok.astype(np.float64), w, mode='valid')
        mu[lo + win - 1:hi] = np.where(k == win, s / win, np.nan)
    return mu


# ---------------------------------------------------------------------------
# 月度层
# ---------------------------------------------------------------------------
def month_end_dates(all_dates):
    dates = pd.Index(pd.to_datetime(all_dates)).sort_values()
    return pd.Series(dates, index=dates).groupby(dates.to_period('M')).max().to_numpy(), dates


def build_chao_wu_monthly(daily, all_dates, win=WIN):
    """朝没晨雾 / 午蔽古木: 个股自身过去 win 个交易日日均值, 取市场月末当日的输出。"""
    d = daily.reset_index().sort_values(['ts_code', 'trade_date']).reset_index(drop=True)
    d['fct_chao'] = _roll_mean(d['Daily_chao'].to_numpy(), d['ts_code'].to_numpy(), win)
    d['fct_wu'] = _roll_mean(d['Daily_wu'].to_numpy(), d['ts_code'].to_numpy(), win)
    mends, _ = month_end_dates(all_dates)
    f = d[d['trade_date'].isin(set(mends))].dropna(subset=['fct_chao', 'fct_wu'])
    log(f'  朝没/午蔽月度值: {len(f):,} 行')
    return f.set_index(['trade_date', 'ts_code']).sort_index()[['fct_chao', 'fct_wu']]


def build_ye_monthly(daily, all_dates, win=WIN):
    """夜眠霜路: 全局日历末 win 日 Daily_tint 序列的截面 Pearson |ρ| 均值。"""
    wide = daily['Daily_tint'].unstack('ts_code')          # date × stock
    mends, dates = month_end_dates(all_dates)

    rows = []
    for M in mends:
        w = dates[dates <= M][-win:]
        if len(w) < win:
            continue
        sub = wide.reindex(w).dropna(how='any', axis=1)    # 20 日齐全的股票
        N0 = sub.shape[1]
        if N0 < 10:
            continue
        Mx = sub.to_numpy(dtype=np.float64)                # (20, p)
        sd = Mx.std(axis=0, ddof=1)
        # 剔除 20 日 t-intercept 完全不变(零方差)的股票: 否则相关系数无定义,
        # 0/0 = NaN 会沿行/列传播, 使整个月末截面全部变成 NaN。
        ok = sd > 0
        if ok.sum() < 10:
            continue
        Mx = Mx[:, ok]
        codes = sub.columns[ok]
        N = Mx.shape[1]
        z = (Mx - Mx.mean(axis=0)) / Mx.std(axis=0, ddof=1)
        corr = (z.T @ z) / (Mx.shape[0] - 1)
        np.fill_diagonal(corr, 0.0)
        np.abs(corr, out=corr)
        val = corr.sum(axis=1) / (N - 1)
        rows.append(pd.DataFrame({'trade_date': M, 'ts_code': codes, 'fct_ye': val}))
        log(f'  夜眠霜路 {pd.Timestamp(M).date()}: 窗口 {win} 日全齐 {N0}, 有效 {N}')

    if not rows:
        empty_idx = pd.MultiIndex.from_arrays([[], []], names=['trade_date', 'ts_code'])
        return pd.DataFrame({'fct_ye': pd.Series(dtype=float)}, index=empty_idx)
    fct = pd.concat(rows, ignore_index=True)
    return fct.set_index(['trade_date', 'ts_code']).sort_index()


def build_monthly(daily, all_dates):
    cw = build_chao_wu_monthly(daily, all_dates)
    ye = build_ye_monthly(daily, all_dates)
    fct = cw.join(ye, how='left').sort_index()

    for c in ['fct_chao', 'fct_wu', 'fct_ye']:
        fct[c + '_z'] = fct.groupby(level='trade_date')[c].transform(
            lambda s: (s - s.mean()) / (s.std() + 1e-300))
    fct['fct_huayin'] = (fct['fct_chao_z'] + fct['fct_wu_z'] - fct['fct_ye_z']) / 3.0
    return fct[FCT_COLS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--start', default=dl.START)
    ap.add_argument('--end', default=dl.END)
    ap.add_argument('--limit-days', type=int, default=None, help='只跑前 N 个交易日(冒烟测试)')
    ap.add_argument('--f-mode', choices=['reduced', 'full'], default='reduced',
                    help='F-all 口径: reduced=仅滞后系数的联合检验 F(5,228)(默认, 研报标注的自由度); '
                         'full=整回归 F(6,228)(敏感性)')
    ap.add_argument('--exclude-bj', action='store_true',
                    help='股票池剔除北交所 (.BJ); 研报样本期 2013-2023 尚无北交所')
    args = ap.parse_args()

    log('Step 1 日频层: 读取价格面板 (只用来界定当日真实交易的股票) ...')
    price = dl.load_price_panel(start=args.start, end=args.end, cols=['close'], verbose=True)
    all_dates = np.sort(price.index.get_level_values('trade_date').unique())
    by_date = {d: sub.index.get_level_values('ts_code')
               for d, sub in price.groupby(level='trade_date', sort=False)}

    log('Step 2 分钟层 → 日度层: 逐股逐日 1 分钟 OLS ...')
    daily = build_daily_panel(args.start, args.end, by_date, args.f_mode,
                              args.limit_days, args.exclude_bj)

    log('Step 3 月度层: 20 日均值 + 全局日历截面相关 + 截面 z-score 合成 ...')
    fct = build_monthly(daily, all_dates)
    log(f'月度因子面板: {len(fct):,} 行 (月底 × 股票)')

    # Step 4: 对齐日频面板并前向填充(无前视)
    price_index = price.index.sort_values()
    fct_full = fct.reindex(price_index).groupby(level='ts_code', sort=False).ffill()
    fct_full = fct_full.reindex(price_index)

    # ---- 输出路径: 冒烟/非默认口径绝不覆盖正式产物 ----
    out_path = FCT_OUT
    tags = []
    if args.limit_days:
        tags.append(f'smoke_{args.limit_days}d')
    if args.f_mode != 'reduced':
        tags.append(f'f_mode_{args.f_mode}')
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
    if len(fct):
        last_d = fct.index.get_level_values('trade_date').max()
        print(f'\n=== 最后一个月底({pd.Timestamp(last_d).date()}) 因子截面统计 ===')
        print(fct.loc[last_d].describe().loc[['mean', 'std', 'count']].T.round(6).to_string())


if __name__ == '__main__':
    main()
