# -*- coding: utf-8 -*-
"""
“完整潮汐”因子构建
==================
基于方正证券《个股成交量的潮汐变化及“潮汐”因子构建——多因子选股系列研究之二》
(曹春晓, 2022-05-08)。

数据: <仓库根目录>/行情数据/minute/1min/year=YYYY/month=MM.parquet  (唯一数据源)
      分钟频取数统一走 pull_minute_amount.py (规范第九条), 本因子取 09:31..15:00 共 240 根
      (研报口径就是"240 分钟", 09:30 集合竞价那根不参与)。日频取 行情数据/daily,
      只用来界定“当日真实交易”的股票池。

流水线 (规范第十条 分钟层 → 日度层 → 月度层):

  Step 1  分钟层 (逐股逐日, 240 根 bar, 全部在同一交易日内)
          邻域成交量 NV_t = Σ_{k=-4..4} V_{t+k}      (9 分钟居中窗口, 20 个价格式的“局部放量”)

  Step 2  日度层 (当日截面各股各自独立, 只用当日数据)
          顶峰时刻 t = argmax NV_t                    (候选 t = 第 6..232 分钟, 0-based 5..231)
          涨潮时刻 m = argmin NV_t, t ∈ [第 5 分钟, t−1]
          退潮时刻 n = argmin NV_t, t ∈ [t+1, 第 233 分钟]
          全潮汐   Daily_full   = (C_n − C_m) / C_m / (n − m)
          强弱判定: V_m < V_n → 涨潮为强势半潮汐, 否则退潮为强势半潮汐
          强势半潮汐 Daily_strong = 强势段的 (C_末 − C_起) / C_起 / 持续分钟数
          弱势半潮汐 Daily_weak   = 弱势段的 (C_末 − C_起) / C_起 / 持续分钟数

  Step 3  月度层 (每月末, 个股自身过去 20 个交易日)
          fct_tide_full      = mean(Daily_full)                 (全潮汐, 负向)
          fct_tide_strong    = mean(Daily_strong)               (强势半潮汐, 负向)
          fct_tide_weak_mean = mean(Daily_weak)                 (激进弱势半潮汐, 负向)
          fct_tide_weak_std  = std(Daily_weak, ddof=1)          (稳定弱势半潮汐, 负向)
          fct_wqd            = 0.5 × z(强势) + 0.5 × z(稳定弱势)  (完整潮汐, 负向)
                                z 为当月截面标准化 (两分量量级差 ~80 倍, 必须 z 后等权)

  Step 4  月度因子按个股前向填充(ffill)到日频面板, 与日频索引对齐 (无前视)

口径说明 (研报未写死、本文的取舍):
  * 研报样本是 240 分钟/日, 本文取 09:31..15:00 共 240 根; 09:30 集合竞价那根不参与。
  * 邻域成交量是【居中】窗口 (含前后各 4 分钟), 只用于定位顶峰/涨潮/退潮, 不跨日。
  * 研报只给出涨潮/退潮的搜索区间 [5, t−1]、[t+1, 233], 没有写顶峰候选区间。为保证两个区间
    都非空, 本文取 t ∈ [6, 232] (1-based) = 0-based [5, 231]。
  * 并列（多个相同最小值/最大值）取最早出现的分钟 (前缀扫描严格小于、后缀扫描小于等于)。
  * 某日邻域成交量全部无效（停牌/无成交）时, 该股票-日三列皆空。

运行:
  python factor_build_完整潮汐.py
  python factor_build_完整潮汐.py --limit-days 5          # 冒烟测试 (另存, 不覆盖正式产物)
  python factor_build_完整潮汐.py --exclude-bj            # 敏感性: 剔除北交所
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


BASE = os.path.dirname(_HERE)                 # 因子资产/完整潮汐因子/
FCT_OUT = os.path.join(BASE, 'fct_df.parquet')

NBAR = 240       # 09:31..11:30 (120) + 13:01..15:00 (120)
WIN = 20         # 日度 → 月度的窗口长度

MINUTE_COLS = ['trade_date', 'ts_code', 'trade_time', 'close', 'vol']

FCT_COLS = ['fct_tide_full', 'fct_tide_strong', 'fct_tide_weak_mean',
            'fct_tide_weak_std', 'fct_wqd']
DAILY_COLS = ['Daily_full', 'Daily_strong', 'Daily_weak']

# 分钟数 (hour*60+minute) → 当日 bar 位置 0..239; 盘后固定价格交易等不在映射内, 记为 -1
POS_OF = np.full(24 * 60, -1, dtype=np.int16)
POS_OF[571:691] = np.arange(120)               # 09:31..11:30 → 0..119
POS_OF[781:901] = np.arange(120, 240)          # 13:01..15:00 → 120..239

# 顶峰候选与涨潮/退潮搜索边界 (0-based, 对应研报 1-based 的 [6,232]、[5,t-1]、[t+1,233])
PEAK_LO, PEAK_HI = 5, 231
TROUGH_LO = 4          # 涨潮时刻下界 (研报 1-based 第 5 分钟)
TROUGH_HI = 232        # 退潮时刻上界 (研报 1-based 第 233 分钟)


# ---------------------------------------------------------------------------
# 日度核: 当日成交量/收盘价矩阵 → 全潮汐 / 强势 / 弱势 三段价格变动速率
# ---------------------------------------------------------------------------
def day_tide(V, C):
    """对每个股票-日算潮汐三段价格变动速率。

    V, C : (n, 240) 分钟成交量/收盘价矩阵, 缺失 bar 为 NaN
    返回 (full, strong, weak) 三个 (n,) 数组
    """
    n = V.shape[0]

    # 邻域成交量: t−4..t+4 的 9 分钟求和; 窗口内任一 NaN 则结果 NaN (不补值)
    sw = np.lib.stride_tricks.sliding_window_view(V, 9, axis=1)    # (n, 232, 9)
    NV = np.full((n, NBAR), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        NV[:, 4:236] = sw.sum(axis=2)

    # 顶峰时刻: 候选区间内的最大值 (并列取最早)
    seg = NV[:, PEAK_LO:PEAK_HI + 1]
    has = np.isfinite(seg).any(axis=1)
    t = PEAK_LO + np.argmax(np.where(np.isfinite(seg), seg, -np.inf), axis=1)

    # 前缀最小: P[:,u] = argmin NV[:, 4..u]   (扫描升序 + 严格小于 → 并列取最早)
    P = np.full((n, NBAR), -1, dtype=np.int32)
    bv = np.full(n, np.inf)
    bi = np.full(n, -1, dtype=np.int32)
    for u in range(TROUGH_LO, PEAK_HI):
        v = NV[:, u]
        upd = v < bv
        bv = np.where(upd, v, bv)
        bi = np.where(upd, u, bi)
        P[:, u] = bi

    # 后缀最小: S[:,u] = argmin NV[:, u..232]  (扫描降序 + 小于等于 → 并列取最左)
    S = np.full((n, NBAR), -1, dtype=np.int32)
    bv = np.full(n, np.inf)
    bi = np.full(n, -1, dtype=np.int32)
    for u in range(TROUGH_HI, PEAK_LO, -1):
        v = NV[:, u]
        upd = v <= bv
        bv = np.where(upd, v, bv)
        bi = np.where(upd, u, bi)
        S[:, u] = bi

    rows = np.arange(n)
    m = P[rows, t - 1]          # 涨潮时刻 ∈ [4, t−1]
    q = S[rows, t + 1]          # 退潮时刻 ∈ [t+1, 232]
    ok = has & (m >= 0) & (q >= 0)

    Vm = np.where(ok, NV[rows, np.maximum(m, 0)], np.nan)
    Vn = np.where(ok, NV[rows, np.maximum(q, 0)], np.nan)
    Cm = C[rows, np.maximum(m, 0)]
    Ct = C[rows, t]
    Cn = C[rows, np.maximum(q, 0)]

    with np.errstate(divide='ignore', invalid='ignore'):
        full = (Cn - Cm) / Cm / (q - m)
        leg_up = (Ct - Cm) / Cm / (t - m)        # 涨潮段速率
        leg_down = (Cn - Ct) / Ct / (q - t)      # 退潮段速率
        strong = np.where(Vm < Vn, leg_up, leg_down)
        weak = np.where(Vm < Vn, leg_down, leg_up)

    bad = ~np.isfinite(full)
    full = np.where(bad, np.nan, full)
    strong = np.where(bad, np.nan, strong)
    weak = np.where(bad, np.nan, weak)
    return full, strong, weak


# ---------------------------------------------------------------------------
# 分钟层 → 日度层: 逐交易日
# ---------------------------------------------------------------------------
def build_daily_panel(start, end, by_date, limit_days=None, exclude_bj=False):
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
        pos_all = POS_OF[hm]                       # 09:30 与北交所盘后交易 → -1
        keep = pos_all >= 0
        dates = df['trade_date'].to_numpy()[keep]
        codes = df['ts_code'].to_numpy()[keep]
        pos = pos_all[keep]
        C = df['close'].to_numpy(dtype=float)[keep]
        Vv = df['vol'].to_numpy(dtype=float)[keep]
        del df, hm, pos_all, keep

        in_range = (dates >= t_begin) & (dates < t_end)
        if not in_range.all():
            dates, codes, pos = dates[in_range], codes[in_range], pos[in_range]
            C, Vv = C[in_range], Vv[in_range]
        if exclude_bj:
            m_bj = np.array([not c.endswith('.BJ') for c in codes]) if len(codes) else np.array([],
                                                                                                bool)
            if not m_bj.all():
                dates, codes, pos = dates[m_bj], codes[m_bj], pos[m_bj]
                C, Vv = C[m_bj], Vv[m_bj]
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
            Ci = np.full((n, NBAR), np.nan)
            Vi = np.full((n, NBAR), np.nan)
            Ci[rr, pp] = C[a:b][sel_row]
            Vi[rr, pp] = Vv[a:b][sel_row]

            full, strong, weak = day_tide(Vi, Ci)
            pieces.append(pd.DataFrame({'trade_date': day, 'ts_code': codes_all[sub_codes][real],
                                        'Daily_full': full, 'Daily_strong': strong,
                                        'Daily_weak': weak}))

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
    r = d.groupby('ts_code', sort=False)['Daily_full'].rolling(win, min_periods=win)
    d['fct_tide_full'] = r.mean().reset_index(level=0, drop=True).reindex(d.index)

    r = d.groupby('ts_code', sort=False)['Daily_strong'].rolling(win, min_periods=win)
    d['fct_tide_strong'] = r.mean().reset_index(level=0, drop=True).reindex(d.index)

    r = d.groupby('ts_code', sort=False)['Daily_weak'].rolling(win, min_periods=win)
    d['fct_tide_weak_mean'] = r.mean().reset_index(level=0, drop=True).reindex(d.index)
    d['fct_tide_weak_std'] = r.std().reset_index(level=0, drop=True).reindex(d.index)

    mends, _ = month_end_dates(all_dates)
    f = d[d['trade_date'].isin(set(mends))].copy()

    # 完整潮汐 = 强势半潮汐 + 稳定弱势半潮汐 等权。
    # 两分量量级差约 80 倍 (强势段是均值为 0 的“速率”, 稳定弱势是标准差, 恒正且更大量级),
    # 直接对原始值等权会让合成因子与“稳定弱势”相关 0.999, 等于只用了后者;
    # 研报合成 IC(-7.90%) 高于两个分量(强势 -4.88%、稳定弱势 -6.97%), 只可能来自
    # “先截面 z 标准化再等权”。故按当月截面 z 后等权, 与花隐林间的合成口径一致。
    for c in ('fct_tide_strong', 'fct_tide_weak_std'):
        g = f.groupby('trade_date')[c]
        f[c + '_z'] = (f[c] - g.transform('mean')) / g.transform('std')

    f['fct_wqd'] = 0.5 * f['fct_tide_strong_z'] + 0.5 * f['fct_tide_weak_std_z']
    f = f.dropna(subset=FCT_COLS, how='all')
    log(f'月末截面: {len(f):,} 行 × {f["trade_date"].nunique()} 个月底')
    return f.set_index(['trade_date', 'ts_code']).sort_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--start', default=dl.START)
    ap.add_argument('--end', default=dl.END)
    ap.add_argument('--limit-days', type=int, default=None, help='只跑前 N 个交易日(冒烟测试)')
    ap.add_argument('--exclude-bj', action='store_true',
                    help='股票池剔除北交所 (.BJ); 研报样本期 2013-2022 尚无北交所')
    args = ap.parse_args()

    log('Step 1 日频层: 读取价格面板 (只用来界定当日真实交易的股票) ...')
    price = dl.load_price_panel(start=args.start, end=args.end, cols=['close'], verbose=True)
    all_dates = np.sort(price.index.get_level_values('trade_date').unique())
    by_date = {d: sub.index.get_level_values('ts_code')
               for d, sub in price.groupby(level='trade_date', sort=False)}

    log('Step 2 分钟层 → 日度层: 每日 240 根 bar, 逐日定位顶峰/涨潮/退潮 ...')
    daily = build_daily_panel(args.start, args.end, by_date, args.limit_days, args.exclude_bj)

    log('Step 3 月度层: 个股自身 20 交易日均值/标准差, 等权合成 ...')
    fct = build_monthly(daily, all_dates)
    fct = fct[FCT_COLS]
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
