# -*- coding: utf-8 -*-
"""
“勇攀高峰”因子构建
==================
基于方正证券《个股波动率的变动及“勇攀高峰”因子构建——多因子选股系列研究之三》
(曹春晓, 2022-05-30)。

数据: <仓库根目录>/行情数据/minute/1min/year=YYYY/month=MM.parquet  (唯一数据源)
      取数入口为 pull_minute_amount.py (项目规范第九条), 保留 09:30..11:30 与 13:01..15:00
      共 241 根 bar (剔除北交所 15:01..15:30 盘后固定价格交易)。
      日频取 <仓库根目录>/行情数据/daily/year=YYYY.parquet (只用来界定“当日真实交易”的股票池)。

流水线 (规范第十条 “分钟层 → 日度层 → 月度层” 三层结构):

  Step 1  分钟层 (逐股逐日, 241 根 bar, 全部在同一交易日内)
          更优波动率 v_t = [ std(P_t) / mean(P_t) ]²
                          P_t = {O,H,L,C}_{t−4..t} 共 20 个价格 (同一 session 内, 不跨午休)
          分钟收益率 r_t = C_t / C_{t−1} − 1
          收益波动比 q_t = r_t / v_t

  Step 2  日度层 (当日全市场截面, 只用当日数据)
          当日 v 的均值 mean_v 与标准差 std_v (ddof=1)  →  异常高波动分钟: v_t ≥ mean_v + std_v
          Daily_yp (勇攀高峰) = Cov(v_t, q_t)  仅在异常高波动分钟子集上 (ddof=1)
          Daily_zs (灾后重建) = Cov(v_t, q_t)  在全部有效分钟上 (研报第 2 节的对照因子)

  Step 3  月度层 (每月末, 个股自身过去 20 个交易日)
          月均攀登 = mean(Daily_yp)          月稳攀登 = std(Daily_yp, ddof=1)
          勇攀高峰 = 0.5 × 月均攀登 − 0.5 × 月稳攀登     (正向因子, 越大越好)
          注: 研报只写“二者等权合成”。但研报自己给出的 Rank IC 为 月均 +3.94%、月稳 −6.06%、
              合成 +5.62%——若原样相加, 合成只能是负的 (本数据实测 −5.2%), 与 +5.62% 相反;
              把月稳按有效方向取负后相加, 实测 +5.7%, 与研报一致。故“等权”指两个分量各按
              自身的有效方向、权重各 0.5。
          灾后重建 = 0.5 × 月均重建 + 0.5 × 月稳重建     (负向因子, 仅作对照, --with-zs 时才输出)

  Step 4  月度因子按个股前向填充(ffill)到日频面板, 与日频索引对齐 (无前视)

两个口径开关 (默认口径与敏感性口径):
  --minute-mode edge   (默认) 剔除开盘 4 根与收盘 4 根: 取样分钟 09:34..14:56, 共 233 个
  --minute-mode lunch  5 分钟窗口不跨午休: 上午 09:34..11:30 + 下午 13:05..15:00, 共 233 个
  两者都严格复现研报“全天 233 分钟”的说法 (241 − 4 − 4 = 233 / 117 + 116 = 233)。
  --vol-mode close     敏感性: 用“收盘波动率”(只用 5 个分钟收盘价) 替换“更优波动率”

运行:
  python factor_build_勇攀高峰.py                    # 全区间主口径
  python factor_build_勇攀高峰.py --limit-days 5     # 冒烟测试 (另存, 不覆盖正式产物)
  python factor_build_勇攀高峰.py --minute-mode lunch      # 敏感性
  python factor_build_勇攀高峰.py --vol-mode close         # 敏感性 (研报 3.3 节的“因子2”)
  python factor_build_勇攀高峰.py --with-zs                # 附带输出灾后重建三列 (对照用)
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

import data_loader as dl         # noqa: E402  日频面板 + 样本区间常量
import pull_minute_amount as mp  # noqa: E402  分钟频数据获取 (规范第九条统一入口)

t0 = time.time()


def log(msg):
    print(f'[{time.time() - t0:7.1f}s] {msg}', flush=True)


BASE = os.path.dirname(_HERE)                 # 因子资产/勇攀高峰因子/
FCT_OUT = os.path.join(BASE, 'fct_df.parquet')

NBAR = 241       # 09:30..11:30 (121) + 13:01..15:00 (120)
WIN = 20         # 日度 → 月度的窗口长度
N_PRICE = 20     # 更优波动率: 5 分钟 × OHLC
N_MIN = 5        # 收盘波动率: 5 个分钟收盘价

MINUTE_COLS = ['trade_date', 'ts_code', 'trade_time', 'open', 'high', 'low', 'close']

FCT_COLS = ['fct_yp_mean', 'fct_yp_std', 'fct_ypgf']
ZS_COLS = ['fct_zs_mean', 'fct_zs_std', 'fct_zsjs']
DAILY_COLS = ['Daily_yp', 'Daily_zs']

# 分钟数 (hour*60+minute) → 当日 bar 位置 0..240; 盘后固定价格交易等不在映射内, 记为 -1
POS_OF = np.full(24 * 60, -1, dtype=np.int16)
POS_OF[570:691] = np.arange(121)              # 09:30..11:30 → 0..120
POS_OF[781:901] = np.arange(121, 241)         # 13:01..15:00 → 121..240


def minute_positions(mode):
    """参与日度协方差的分钟位置 (bar 位置, 而非钟点)。

    edge : 09:34..14:56 —— 剔除开盘 4 根 (更优波动率需回看 t−4) 与收盘 4 根 (收盘集合竞价),
           5 分钟窗口在 13:01..13:04 会跨午休。
    lunch: 上午 09:34..11:30 + 下午 13:05..15:00 —— 5 分钟窗口严格不跨午休。
    """
    if mode == 'edge':
        return np.arange(4, 237)                       # 233 个
    if mode == 'lunch':
        return np.r_[np.arange(4, 121), np.arange(125, 241)]   # 117 + 116 = 233
    raise ValueError(mode)


# ---------------------------------------------------------------------------
# 日度核: 当日 OHLC 矩阵 → 勇攀高峰 / 灾后重建 的日度协方差
# ---------------------------------------------------------------------------
def day_cov(O, H, L, C, vt, vol_mode='optimal'):
    """对每个股票-日算异常高波动分钟上的协方差 (勇攀高峰) 与全分钟协方差 (灾后重建)。

    O/H/L/C : (n, 241) 分钟价格矩阵, 缺失 bar 为 NaN
    vt      : 参与计算的 bar 位置
    返回 (cov_yp, cov_zs, n_sel, n_all)
    """
    n = O.shape[0]
    m = vt.size

    # ---- 更优波动率: 窗口内 20 个价格的 std / mean 之平方 ----
    # 两遍法 (先均值、再离差平方和): 避免 E[x²]−E[x]² 在价格近乎不动时的灾难性抵消。
    m1 = np.zeros((n, m))
    mx = np.full((n, m), -np.inf)
    mn = np.full((n, m), np.inf)
    if vol_mode == 'optimal':
        prices = (O, H, L, C)
        cnt = N_PRICE
    elif vol_mode == 'close':
        prices = (C,)          # 敏感性口径: 只用 5 个分钟收盘价 (“收盘波动率”)
        cnt = N_MIN
    else:
        raise ValueError(vol_mode)
    for k in range(5):
        for X in prices:
            A = X[:, vt - k]
            m1 += A
            np.maximum(mx, A, out=mx)
            np.minimum(mn, A, out=mn)
    mu = m1 / cnt
    ss = np.zeros_like(mu)
    for k in range(5):
        for X in prices:
            d = X[:, vt - k] - mu
            ss += d * d
    sd = np.sqrt(ss / (cnt - 1))
    # 窗口内价格完全不动 (一字板/极稀薄成交): 波动率在数学上恒为 0, 但浮点求和噪声会让它变成
    # ~1e-14 的伪小值, 使“收益波动比 = r / v”出现 0/0 或 1e15 级伪值; 更麻烦的是“是否恰好
    # 算成 0”取决于求和顺序, 独立复算与构建产物会因此对同一个分钟给出不同判定
    # (实测北交所 920892.BJ 2025-12-29 有 6 个这样的分钟, 当月因子差 2%)。
    # 判据改用价格的精确极差 max == min, 与求和顺序无关: 该分钟无可识别波动, 波动率置 0 → 剔除。
    sd = np.where(mx == mn, 0.0, sd)

    with np.errstate(divide='ignore', invalid='ignore'):
        vopt = (sd / mu) ** 2          # 更优波动率 (无量纲, 与复权无关)
        r = C[:, 1:] / C[:, :-1] - 1.0  # 分钟收益率 (13:01 那根含午休跳空, edge 口径下不会被用到)
    rv = np.full_like(C, np.nan)
    rv[:, 1:] = r
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = rv[:, vt] / vopt       # 收益波动比

    # 一字板/停牌/零价格: v = 0 → 比值为 inf 或 nan, 一并剔除
    ok = np.isfinite(vopt) & np.isfinite(ratio)
    v = np.where(ok, vopt, np.nan)
    q = np.where(ok, ratio, np.nan)

    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        mu_v = np.nanmean(v, axis=1)
        sd_v = np.nanstd(v, axis=1, ddof=1)
        sel = v >= (mu_v + sd_v)[:, None]          # 异常高波动分钟

        # ---- 勇攀高峰: 仅在异常高波动分钟子集上的协方差 ----
        vs = np.where(sel, v, np.nan)
        qs = np.where(sel, q, np.nan)
        n_sel = np.isfinite(vs).sum(axis=1)
        mvs = np.nanmean(vs, axis=1)
        mqs = np.nanmean(qs, axis=1)
        cov_yp = np.nansum((vs - mvs[:, None]) * (qs - mqs[:, None]), axis=1) \
            / np.maximum(n_sel - 1, 1)
        cov_yp[n_sel < 2] = np.nan

        # ---- 灾后重建: 全部有效分钟的协方差 ----
        n_all = np.isfinite(v).sum(axis=1)
        mq = np.nanmean(q, axis=1)
        cov_zs = np.nansum((v - mu_v[:, None]) * (q - mq[:, None]), axis=1) \
            / np.maximum(n_all - 1, 1)
        cov_zs[n_all < 2] = np.nan

    return cov_yp, cov_zs, n_sel, n_all


# ---------------------------------------------------------------------------
# 分钟层 → 日度层: 逐交易日
# ---------------------------------------------------------------------------
def build_daily_panel(start, end, by_date, vt, vol_mode='optimal',
                      limit_days=None, exclude_bj=False):
    """遍历月份文件, 逐交易日构建日度面板 (index=(trade_date, ts_code))。

    by_date : {交易日: 当日日频面板的 ts_code Index} —— 用来界定“当日真实交易”的股票,
              排除分钟层对停牌日的满档零量填充行。
    """
    pieces = []
    n_days = 0
    t_begin, t_end = pd.Timestamp(start), pd.Timestamp(end)
    for y, mo, path in mp.iter_minute_months(start, end):
        df = pd.read_parquet(path, columns=MINUTE_COLS)
        hm = (df['trade_time'].dt.hour * 60 + df['trade_time'].dt.minute).to_numpy()
        pos_all = POS_OF[hm]                       # 盘后固定价格交易 → -1
        keep = pos_all >= 0
        dates = df['trade_date'].to_numpy()[keep]
        codes = df['ts_code'].to_numpy()[keep]
        pos = pos_all[keep]
        O = df['open'].to_numpy(dtype=float)[keep]
        H = df['high'].to_numpy(dtype=float)[keep]
        L = df['low'].to_numpy(dtype=float)[keep]
        C = df['close'].to_numpy(dtype=float)[keep]
        del df, hm, pos_all, keep

        in_range = (dates >= t_begin) & (dates < t_end)
        if not in_range.all():
            dates, codes, pos = dates[in_range], codes[in_range], pos[in_range]
            O, H, L, C = O[in_range], H[in_range], L[in_range], C[in_range]
        if exclude_bj:
            m_bj = np.array([not c.endswith('.BJ') for c in codes]) if len(codes) else np.array([],
                                                                                                bool)
            if not m_bj.all():
                dates, codes, pos = dates[m_bj], codes[m_bj], pos[m_bj]
                O, H, L, C = O[m_bj], H[m_bj], L[m_bj], C[m_bj]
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
            real = dm.get_indexer(codes_all[sub_codes]) >= 0     # 当日真实交易
            if not real.any():
                continue
            remap = np.full(len(sub_codes), -1, dtype=np.int32)
            remap[real] = np.arange(int(real.sum()))
            row_map = remap[sub_ids]
            sel_row = row_map >= 0
            rr = row_map[sel_row]
            pp = pos[a:b][sel_row]
            n = int(real.sum())

            if pp.max() >= NBAR:
                raise ValueError(f'单只股票单日 bar 数超过 {NBAR}: {pp.max() + 1}')
            Oi = np.full((n, NBAR), np.nan)
            Hi = np.full((n, NBAR), np.nan)
            Li = np.full((n, NBAR), np.nan)
            Ci = np.full((n, NBAR), np.nan)
            Oi[rr, pp] = O[a:b][sel_row]
            Hi[rr, pp] = H[a:b][sel_row]
            Li[rr, pp] = L[a:b][sel_row]
            Ci[rr, pp] = C[a:b][sel_row]

            yp, zs, nsel, nall = day_cov(Oi, Hi, Li, Ci, vt, vol_mode)
            pieces.append(pd.DataFrame({'trade_date': day, 'ts_code': codes_all[sub_codes][real],
                                        'Daily_yp': yp, 'Daily_zs': zs}))

            n_days += 1
            if limit_days and n_days >= limit_days:
                break
        log(f'{y}-{mo:02d}: 累计 {n_days} 个交易日, 日度行数 {sum(len(p) for p in pieces):,}')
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


def build_monthly(daily, all_dates, win=WIN):
    """个股自身过去 win 个交易日的均值/标准差, 取市场月末当日的输出 (规范第十条 4/5 款)。"""
    d = daily.reset_index().sort_values(['ts_code', 'trade_date']).reset_index(drop=True)
    for src, base in (('Daily_yp', 'fct_yp'), ('Daily_zs', 'fct_zs')):
        r = d.groupby('ts_code', sort=False)[src].rolling(win, min_periods=win)
        d[base + '_mean'] = r.mean().reset_index(level=0, drop=True).reindex(d.index)
        d[base + '_std'] = r.std().reset_index(level=0, drop=True).reindex(d.index)
    # 月稳攀登是负向分量 (研报 -6.06%), 按有效方向取负后与月均等权 (研报 +5.62%; 见模块 docstring)
    d['fct_ypgf'] = 0.5 * d['fct_yp_mean'] - 0.5 * d['fct_yp_std']
    d['fct_zsjs'] = 0.5 * d['fct_zs_mean'] + 0.5 * d['fct_zs_std']

    mends, _ = month_end_dates(all_dates)
    f = d[d['trade_date'].isin(set(mends))].copy()
    f = f.dropna(subset=FCT_COLS + ZS_COLS, how='all')
    log(f'月末截面: {len(f):,} 行 × {f["trade_date"].nunique()} 个月底')
    return f.set_index(['trade_date', 'ts_code']).sort_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--start', default=dl.START)
    ap.add_argument('--end', default=dl.END)
    ap.add_argument('--limit-days', type=int, default=None, help='只跑前 N 个交易日(冒烟测试)')
    ap.add_argument('--minute-mode', choices=['edge', 'lunch'], default='edge',
                    help='edge=剔除开盘4根与收盘4根(默认); lunch=5分钟窗口不跨午休(敏感性)')
    ap.add_argument('--vol-mode', choices=['optimal', 'close'], default='optimal',
                    help='optimal=更优波动率(默认); close=收盘波动率(研报3.3节“因子2”, 敏感性)')
    ap.add_argument('--exclude-bj', action='store_true',
                    help='股票池剔除北交所 (.BJ); 研报样本期 2013-2022 尚无北交所')
    ap.add_argument('--with-zs', action='store_true',
                    help='额外输出灾后重建三列 (研报第2节的对照因子, 用于校验日度核)')
    args = ap.parse_args()

    vt = minute_positions(args.minute_mode)

    log('Step 1 日频层: 读取价格面板 (只用来界定当日真实交易的股票) ...')
    price = dl.load_price_panel(start=args.start, end=args.end, cols=['close'], verbose=True)
    all_dates = np.sort(price.index.get_level_values('trade_date').unique())
    by_date = {d: sub.index.get_level_values('ts_code')
               for d, sub in price.groupby(level='trade_date', sort=False)}

    log(f'Step 2 分钟层 → 日度层: 每日 {vt.size} 个有效分钟, 逐日算 更优波动率/收益波动比/协方差 ...')
    daily = build_daily_panel(args.start, args.end, by_date, vt, args.vol_mode,
                              args.limit_days, args.exclude_bj)

    log('Step 3 月度层: 个股自身 20 交易日均值/标准差, 等权合成 ...')
    fct = build_monthly(daily, all_dates)
    keep = FCT_COLS + (ZS_COLS if args.with_zs else [])
    fct = fct[keep]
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
    if args.minute_mode != 'edge':
        tags.append(f'minute_mode_{args.minute_mode}')
    if args.vol_mode != 'optimal':
        tags.append(f'vol_mode_{args.vol_mode}')
    if args.exclude_bj:
        tags.append('exclude_bj')
    if args.with_zs:
        tags.append('with_zs')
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
