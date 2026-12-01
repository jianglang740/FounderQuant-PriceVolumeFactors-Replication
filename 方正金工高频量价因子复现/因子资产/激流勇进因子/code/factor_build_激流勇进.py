# -*- coding: utf-8 -*-
"""
“激流勇进”因子构建
==================
基于方正证券《个股交易放量期间的买入强度刻画与"激流勇进"因子构建——多因子选股系列研究之十九》
(曹春晓, 2024-08-29)。

数据: <仓库根目录>/行情数据/minute/1min/year=YYYY/month=MM.parquet  (唯一数据源)
      分钟频取数统一走 pull_minute_amount.py (规范第九条): 09:31..15:00 共 240 根,
      本因子按研报"剔除开盘和收盘"取 09:32..14:59 共 238 根为日内全集
      (09:31 含隔夜跳空、15:00 属收盘集合竞价)。

流水线 (规范第十条 分钟层 → 日度层 → 月度层):

  Step 1  分钟层 (逐股逐日, 238 根)
          邻域成交量  V5_k = Σ_{j=k-4..k} v_j          (含当分钟与前 4 分钟)
          放量 / 缩量  V5_k > V5_{k-1} ? 放量 : 缩量    (严格大于; 相等算缩量)
          上涨 / 下跌  C_k / C_{k-4} - 1 > 0 ? 上涨 : 下跌
  Step 2  日度层
          四状态: 放量上涨 / 放量下跌 / 缩量上涨 / 缩量下跌
          状态内买入强度 (研报 §2.2 引《之·五》的"金额比例与成交量比例的差值"):
              BuyStr_s = Σ_{k∈s} a_k / Σ a_k  -  Σ_{k∈s} v_k / Σ v_k
          Daily_jjxj = BuyStr(放量下跌)                    (正向因子)
  Step 3  月度层 (每月末, 个股自身过去 20 个交易日)
          fct_jjxj = mean(Daily_jjxj)
  Step 4  月度因子按个股前向填充(ffill)到日频面板, 与日频索引对齐 (无前视)

口径说明 (研报未写死、本文的取舍):
  * 日内全集 238 根 (09:32..14:59); 邻域窗口冷启动的 k<4 不参与; 两状态比较的 k<5 不参与。
  * 上涨/下跌主口径 = 5 分钟收盘价变化 C_k/C_{k-4}-1 > 0; --updown open 改用
    C_k/O_{k-4}-1 > 0 (5 分钟 K 线实体方向, 更贴近研报"依据高开低收"的措辞) 作敏感性。
  * 买入强度是**份额之差**: 金额与成交量都按当日该股票的全集合计归一, 与单位无关。
  * 某日"放量下跌"分钟为空 → 该日为空; 20 日窗口内有效日不足 → 该股当月为空 (不降级)。
  * 因子为**正向**: 放量下跌时买方越坚决, 未来收益越高。

运行:
  python factor_build_激流勇进.py
  python factor_build_激流勇进.py --limit-days 5       # 冒烟测试 (另存)
  python factor_build_激流勇进.py --updown open        # 敏感性: 涨跌用 K 线实体
  python factor_build_激流勇进.py --exclude-bj         # 敏感性: 剔除北交所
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

import data_loader as dl          # noqa: E402
import pull_minute_amount as mp   # noqa: E402

t0 = time.time()


def log(msg):
    print(f'[{time.time() - t0:7.1f}s] {msg}', flush=True)


BASE = os.path.dirname(_HERE)                 # 因子资产/激流勇进因子/
FCT_OUT = os.path.join(BASE, 'fct_df.parquet')

NBAR = 240       # 09:31..11:30 (120) + 13:01..15:00 (120)
U_LO, U_HI = 1, 238   # 日内全集: 位置 1..237 → 09:32..14:59, 共 238 根
WIN = 20

MINUTE_COLS = ['trade_date', 'ts_code', 'trade_time', 'open', 'close', 'vol', 'amount']

FCT_COLS = ['fct_jjxj']
DAILY_COLS = ['Daily_jjxj']

POS_OF = np.full(24 * 60, -1, dtype=np.int16)
POS_OF[571:691] = np.arange(120)               # 09:31..11:30 → 0..119
POS_OF[781:901] = np.arange(120, 240)          # 13:01..15:00 → 120..239


def day_jjxj(O, C, V, A, updown='close'):
    """单个交易日的 (n, 240) 矩阵 → 日激流勇进 (放量下跌状态买入强度)。"""
    n = C.shape[0]
    # 邻域成交量 V5_k (k-4..k)
    sw = np.lib.stride_tricks.sliding_window_view(V[:, U_LO:U_HI + 1], 5, axis=1)  # (n,234,5)
    V5 = np.full((n, NBAR), np.nan)
    V5[:, U_LO + 4:U_HI + 1] = sw.sum(axis=2)
    del sw

    k = np.arange(NBAR)
    valid_k = (k >= U_LO + 5) & (k <= U_HI)       # 需要 V5_k、V5_{k-1}、C_{k-4}
    # 放量: V5_k > V5_{k-1} (严格)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        louder = V5[:, 1:] > V5[:, :-1]
    louder = np.concatenate([np.zeros((n, 1), bool), louder], axis=1)
    # 上涨: 5 分钟收盘变化 / K 线实体
    base = O[:, U_LO:U_HI + 1] if updown == 'open' else C[:, U_LO:U_HI + 1]
    with np.errstate(divide='ignore', invalid='ignore'):
        up5 = C[:, U_LO + 4:U_HI + 1] / base[:, 0:U_HI + 1 - (U_LO + 4)] - 1.0   # base[k-4], k=5..237
    up = np.zeros((n, NBAR), bool)
    up[:, U_LO + 4:U_HI + 1] = up5 > 0

    # 状态: 放量下跌 且 窗口内数据完整 (V5_k, V5_{k-1}, C_k, C_{k-4} 均有效)
    shift5 = lambda X: np.concatenate([np.full((n, 5), np.nan), X[:, :NBAR - 5]], axis=1)
    ok = np.isfinite(V5) & np.isfinite(np.concatenate([V5[:, :1], V5[:, :-1]], axis=1)) \
         & np.isfinite(shift5(C)) & np.isfinite(shift5(base)) & np.isfinite(C)
    sell_mask = louder & (~up) & ok
    sell_mask[:, ~valid_k] = False

    # 当日合计 (全集)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        A_tot = np.nansum(A[:, U_LO:U_HI + 1], axis=1)
        V_tot = np.nansum(V[:, U_LO:U_HI + 1], axis=1)
        A_s = np.nansum(np.where(sell_mask, A, 0.0), axis=1)
        V_s = np.nansum(np.where(sell_mask, V, 0.0), axis=1)
        cnt = sell_mask.sum(axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        bs = A_s / A_tot - V_s / V_tot
    bs = np.where((cnt > 0) & (A_tot > 0) & (V_tot > 0), bs, np.nan)
    return bs


def build_daily(start, end, by_date, updown='close', limit_days=None, exclude_bj=False):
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
        O = df['open'].to_numpy(dtype=float)[keep]
        C = df['close'].to_numpy(dtype=float)[keep]
        V = df['vol'].to_numpy(dtype=float)[keep]
        A = df['amount'].to_numpy(dtype=float)[keep]
        del df, hm, pos_all, keep

        in_range = (dates >= t_begin) & (dates < t_end)
        if not in_range.all():
            dates, codes, pos = dates[in_range], codes[in_range], pos[in_range]
            O, C, V, A = O[in_range], C[in_range], V[in_range], A[in_range]
        if exclude_bj:
            m_bj = np.array([not c.endswith('.BJ') for c in codes]) if len(codes) else np.array([],
                                                                                                bool)
            if not m_bj.all():
                dates, codes, pos = dates[m_bj], codes[m_bj], pos[m_bj]
                O, C, V, A = O[m_bj], C[m_bj], V[m_bj], A[m_bj]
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

            Oi = np.full((m, NBAR), np.nan)
            Ci = np.full((m, NBAR), np.nan)
            Vi = np.full((m, NBAR), np.nan)
            Ai = np.full((m, NBAR), np.nan)
            Oi[rr, pp] = O[a:b][sel_row]
            Ci[rr, pp] = C[a:b][sel_row]
            Vi[rr, pp] = V[a:b][sel_row]
            Ai[rr, pp] = A[a:b][sel_row]

            bs = day_jjxj(Oi, Ci, Vi, Ai, updown)
            pieces.append(pd.DataFrame({'trade_date': day, 'ts_code': codes_all[sub_codes][real],
                                        'Daily_jjxj': bs}))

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
    r = d.groupby('ts_code', sort=False)['Daily_jjxj'].rolling(win, min_periods=win)
    d['fct_jjxj'] = r.mean().reset_index(level=0, drop=True).reindex(d.index)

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
    ap.add_argument('--updown', choices=['close', 'open'], default='close',
                    help='上涨/下跌口径: close=C_k/C_{k-4} (默认); open=C_k/O_{k-4}')
    ap.add_argument('--exclude-bj', action='store_true')
    args = ap.parse_args()

    log('Step 1 日频层: 读取价格面板 (界定当日真实交易的股票) ...')
    price = dl.load_price_panel(start=args.start, end=args.end, cols=['close'], verbose=True)
    all_dates = np.sort(price.index.get_level_values('trade_date').unique())
    by_date = {d: sub.index.get_level_values('ts_code')
               for d, sub in price.groupby(level='trade_date', sort=False)}

    log('Step 2 分钟层 → 日度层: 238 根 bar, 划分放量/缩量 × 上涨/下跌, 算买入强度 ...')
    daily = build_daily(args.start, args.end, by_date, args.updown,
                        args.limit_days, args.exclude_bj)

    log('Step 3 月度层: 个股自身 20 交易日均值 ...')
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
    if args.updown != 'close':
        tags.append(f'updown_{args.updown}')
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
