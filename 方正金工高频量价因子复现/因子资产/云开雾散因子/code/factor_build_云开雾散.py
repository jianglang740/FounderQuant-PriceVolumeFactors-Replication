# -*- coding: utf-8 -*-
"""
云开雾散因子构建
================
基于方正证券《波动率的波动率与投资者模糊性厌恶——多因子选股系列研究之五》(曹春晓, 2022-08)
实现见《方正金工量价因子复现之云开雾散因子.md》。

数据: <仓库根目录>/行情数据/minute/1min/year=YYYY/month=MM.parquet  (唯一数据源)
      取数入口为 pull_minute_amount.py (项目规范第九条), 只用连续竞价时段 09:31..15:00
      共 240 根 bar (剔除 09:30 开盘集合竞价与北交所盘后固定价格交易)

流水线:
  Step 1  分钟收益率 r → 5 分钟滚动波动率 Vol → 5 分钟滚动 Vol-of-Vol 模糊性 Amb
  Step 2  逐股票逐日: 日模糊关联度 / 日模糊金额比 / 日模糊数量比 / 日模糊价差
  Step 3  每月末回溯 20 个交易日: 均(mean) / 稳(std) → 等权合成各系列
  Step 4  修正模糊价差: 10 日滚动 std → 逐日截面 s1/s2 量级复原 → 20 日均值
  Step 5  云开雾散 = (模糊关联度 + 模糊金额比 + 修正模糊价差)/3
  Step 6  月度因子前向填充(ffill)到日频, 与日频面板对齐(无前视)

运行:
  python factor_build_云开雾散.py              # 全区间, 约 8 分钟
  python factor_build_云开雾散.py --limit-days 5   # 只跑前 5 个交易日(冒烟测试)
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


BASE = os.path.dirname(_HERE)                 # 因子资产/云开雾散因子/
FCT_OUT = os.path.join(BASE, 'fct_df.parquet')

WIN = 20        # 月度合成窗口: 20 个交易日
WIN10 = 10      # 修正模糊价差: 10 日滚动 std
NBAR = 240      # 连续竞价分钟数 (09:31..15:00)
ROLL = 5        # Vol / Amb 的滚动窗口

FCT_COLS = [
    'fct_ambcorr_mean', 'fct_ambcorr_std', 'fct_ambcorr',
    'fct_amtratio_mean', 'fct_amtratio_std', 'fct_amtratio',
    'fct_volratio_mean', 'fct_volratio_std', 'fct_volratio',
    'fct_spread_mean', 'fct_spread_std', 'fct_spread',
    'fct_corrspread_mean', 'fct_corrspread',
    'fct_yun_kai_wu_san',
]

DAILY_COLS = ['Daily_AmbCorr', 'Daily_AmtRatio', 'Daily_VolRatio', 'Daily_Spread']


# ---------------------------------------------------------------------------
# 分钟内核: 单日 → 4 个日度因子
# ---------------------------------------------------------------------------
def _roll_std5(x):
    """沿 axis=1 求"过去 5 个位置"的样本标准差(ddof=1), 要求 5 个值全部有效。

    x: (n, L) 数组, NaN 表示该位置无数据(每组长度不足或本身为空)。
    """
    s1 = np.zeros_like(x)
    s2 = np.zeros_like(x)
    cnt = np.zeros_like(x)
    for k in range(ROLL):
        if k == 0:
            xs = x
        else:
            xs = np.full_like(x, np.nan)
            xs[:, k:] = x[:, :-k]
        ok = ~np.isnan(xs)
        s1 += np.where(ok, xs, 0.0)
        s2 += np.where(ok, xs * xs, 0.0)
        cnt += ok
    with np.errstate(invalid='ignore', divide='ignore'):
        var = (s2 - s1 * s1 / cnt) / (cnt - 1)
    return np.where(cnt == ROLL, np.sqrt(np.maximum(var, 0.0)), np.nan)


def _daily_factors_one_day(codes, code_ids, close, amount, vol):
    """单个交易日的分钟数组 → 4 个日度因子。

    codes    : 该日股票代码 (已排序, 唯一)
    code_ids : 每行对应的 codes 下标, 已按股票连续成段
    close/amount/vol : 每行的分钟值
    返回 (n_stock, 4) 的数组。
    """
    n = len(codes)
    # 组内位置 = 行号 - 该组起始行号 (code_ids 连续成段, 用 numpy 求段边界)
    starts = np.concatenate(([0], np.flatnonzero(np.diff(code_ids) != 0) + 1))
    lengths = np.diff(np.append(starts, len(code_ids)))
    pos = np.arange(len(code_ids)) - np.repeat(starts, lengths)
    if len(code_ids) and pos.max() >= NBAR:
        raise ValueError(f'单只股票单日 bar 数超过 {NBAR}: {pos.max() + 1}')

    def mat(values):
        a = np.full((n, NBAR), np.nan)
        a[code_ids, pos] = values
        return a

    A_close = mat(close)
    A_amt = mat(amount)
    A_vol = mat(vol)

    # Step 1: 分钟收益率 → 波动率 → 模糊性 (首个 bar 的收益率为空)
    r = np.full_like(A_close, np.nan)
    r[:, 1:] = A_close[:, 1:] / A_close[:, :-1] - 1.0
    Vol = _roll_std5(r)
    Amb = _roll_std5(Vol)          # 第 1-9 个位置为空

    # Step 2: 只用 Amb 有效的分钟(第 10-240 个位置)
    valid = ~np.isnan(Amb)
    ok_amt = valid & ~np.isnan(A_amt)
    ok_vol = valid & ~np.isnan(A_vol)
    c = valid.sum(axis=1).astype(float)
    c_amt = ok_amt.sum(axis=1).astype(float)
    c_vol = ok_vol.sum(axis=1).astype(float)

    amb = np.where(valid, Amb, 0.0)
    amt = np.where(ok_amt, A_amt, 0.0)
    vol = np.where(ok_vol, A_vol, 0.0)

    s_amb = amb.sum(axis=1)
    s_amt = amt.sum(axis=1)
    s_vol = vol.sum(axis=1)
    s_amb2 = (amb * amb).sum(axis=1)
    s_amt2 = (amt * amt).sum(axis=1)
    s_amb_amt = (amb * amt).sum(axis=1)

    with np.errstate(invalid='ignore', divide='ignore'):
        mean_amb = s_amb / c
        # 2.1 日模糊关联度 = corr(Amb, amount), 用总体矩(1/n)与旧口径一致
        cov = s_amb_amt - s_amb * s_amt / c
        var_a = s_amb2 - s_amb * s_amb / c
        var_b = s_amt2 - s_amt * s_amt / c
        daily_corr = cov / np.sqrt(var_a * var_b)

        # 2.2 / 2.3 起雾时刻(Amb > 当日 Amb 均值) 的金额/数量占比
        fog = valid & (Amb > mean_amb[:, None])
        fog_amt = np.where(fog & ok_amt, A_amt, 0.0).sum(axis=1)
        fog_vol = np.where(fog & ok_vol, A_vol, 0.0).sum(axis=1)
        n_fog_amt = (fog & ok_amt).sum(axis=1).astype(float)
        n_fog_vol = (fog & ok_vol).sum(axis=1).astype(float)
        daily_amtratio = (fog_amt / n_fog_amt) / (s_amt / c_amt)
        daily_volratio = (fog_vol / n_fog_vol) / (s_vol / c_vol)

    out = np.column_stack([daily_corr, daily_amtratio, daily_volratio,
                           daily_amtratio - daily_volratio])      # 列序 = DAILY_COLS
    out = np.where(np.isfinite(out), out, np.nan)
    # 有效分钟不足 2 个的交易日(如全天停牌)整体置空
    return np.where(np.repeat((c >= 2)[:, None], out.shape[1], axis=1), out, np.nan)


def build_daily_panel(start, end, limit_days=None):
    """遍历所有月份文件, 产出日度因子面板, index=(trade_date, ts_code)。"""
    pieces = []
    n_days = 0
    t0, t1 = pd.Timestamp(start), pd.Timestamp(end)
    for y, m, path in mp.iter_minute_months(start, end):
        minute = mp.load_minute_month(y, m)
        minute = minute[(minute['trade_date'] >= t0) & (minute['trade_date'] < t1)]
        if minute.empty:
            continue

        # 月份级预处理: 代码整型化 + 交易日分块边界, 之后逐日只做 numpy 切片
        ids_all, codes_all = pd.factorize(minute['ts_code'], sort=True)
        codes_all = codes_all.to_numpy()
        dates_arr = minute['trade_date'].to_numpy()
        close_arr = minute['close'].to_numpy(dtype=float)
        amt_arr = minute['amount'].to_numpy(dtype=float)
        vol_arr = minute['vol'].to_numpy(dtype=float)
        bnd = np.concatenate(([0], np.flatnonzero(dates_arr[1:] != dates_arr[:-1]) + 1,
                              [len(dates_arr)]))

        for i in range(len(bnd) - 1):
            a, b = int(bnd[i]), int(bnd[i + 1])
            sub_codes, sub_ids = np.unique(ids_all[a:b], return_inverse=True)
            arr = _daily_factors_one_day(sub_codes, sub_ids,
                                         close_arr[a:b], amt_arr[a:b], vol_arr[a:b])
            fac = pd.DataFrame(arr, index=pd.Index(codes_all[sub_codes], name='ts_code'),
                               columns=DAILY_COLS)
            fac.insert(0, 'trade_date', dates_arr[a])
            pieces.append(fac.reset_index())
            n_days += 1
            if limit_days and n_days >= limit_days:
                break
        log(f'{y}-{m:02d}: 累计 {n_days} 个交易日, 日度行数 {sum(len(p) for p in pieces):,}')
        if limit_days and n_days >= limit_days:
            break

    daily = pd.concat(pieces, ignore_index=True)
    daily = daily.set_index(['trade_date', 'ts_code']).sort_index()
    # 与旧口径一致: 四列全空才删 (下游是位置窗口, 多留/少留一行都会改变 20 日窗口)
    before = len(daily)
    daily = daily.dropna(subset=DAILY_COLS, how='all')
    log(f'日度因子面板: {len(daily):,} 行 (删 {before - len(daily):,} 行四列皆空)')
    return daily


# ---------------------------------------------------------------------------
# 月度合成
# ---------------------------------------------------------------------------
def build_monthly(daily):
    """日度面板 → 月度因子面板 (15 列), index=(trade_date, ts_code)。"""
    long = daily.reset_index().sort_values(['ts_code', 'trade_date'])
    long = long.set_index(['ts_code', 'trade_date'])

    g = long.groupby(level='ts_code', sort=False)

    def _roll(col, win, how):
        out = g[col].rolling(win).agg(how)
        return out.reset_index(level=0, drop=True)

    rmean = pd.DataFrame({c: _roll(c, WIN, 'mean') for c in DAILY_COLS})
    rstd = pd.DataFrame({c: _roll(c, WIN, 'std') for c in DAILY_COLS})
    log('20 日均/稳 完成')

    # Step 4: 修正模糊价差
    spread = long['Daily_Spread']
    roll10 = _roll('Daily_Spread', WIN10, 'std')
    neg = spread < 0
    with np.errstate(divide='ignore', invalid='ignore'):
        temp_neg = spread / roll10.where(roll10 > 0)
    temp = spread.where(~neg, temp_neg)

    s1 = spread.where(neg).groupby(level='trade_date').sum()
    s2 = temp.where(temp < 0).groupby(level='trade_date').sum()
    scale = s1 / s2
    scale = scale.where(np.isfinite(scale) & (scale > 0), 1.0)
    corrected = temp.where(~(temp < 0),
                           temp * scale.reindex(temp.index.get_level_values('trade_date')).to_numpy())
    corr20 = corrected.groupby(level='ts_code', sort=False).rolling(WIN).mean()
    corr20 = corr20.reset_index(level=0, drop=True)
    log('修正模糊价差 (10 日 std + 截面 s1/s2) 完成')

    # 每月最后一个交易日
    dates = pd.Index(daily.index.get_level_values('trade_date').unique()).sort_values()
    month_end = pd.Series(dates, index=dates).groupby(dates.to_period('M')).max().to_numpy()
    is_mend = rmean.index.get_level_values('trade_date').isin(set(month_end))
    log(f'月度时点: {len(month_end)} 个月底')

    fct = pd.DataFrame(index=rmean.index[is_mend])
    rm, rs = rmean[is_mend], rstd[is_mend]
    fct['fct_ambcorr_mean'] = rm['Daily_AmbCorr']
    fct['fct_ambcorr_std'] = rs['Daily_AmbCorr']
    fct['fct_amtratio_mean'] = rm['Daily_AmtRatio']
    fct['fct_amtratio_std'] = rs['Daily_AmtRatio']
    fct['fct_volratio_mean'] = rm['Daily_VolRatio']
    fct['fct_volratio_std'] = rs['Daily_VolRatio']
    fct['fct_spread_mean'] = rm['Daily_Spread']
    fct['fct_spread_std'] = rs['Daily_Spread']
    fct['fct_corrspread_mean'] = corr20[is_mend]

    fct['fct_ambcorr'] = (fct['fct_ambcorr_mean'] + fct['fct_ambcorr_std']) / 2.0
    fct['fct_amtratio'] = (fct['fct_amtratio_mean'] + fct['fct_amtratio_std']) / 2.0
    fct['fct_volratio'] = (fct['fct_volratio_mean'] + fct['fct_volratio_std']) / 2.0
    fct['fct_spread'] = (fct['fct_spread_mean'] + fct['fct_spread_std']) / 2.0
    fct['fct_corrspread'] = (fct['fct_corrspread_mean'] + fct['fct_spread_std']) / 2.0
    fct['fct_yun_kai_wu_san'] = (
        fct['fct_ambcorr'] + fct['fct_amtratio'] + fct['fct_corrspread']) / 3.0

    # 索引 (ts_code, trade_date) → (trade_date, ts_code)
    fct = fct.swaplevel(0, 1).sort_index()
    return fct[FCT_COLS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--start', default=dl.START)
    ap.add_argument('--end', default=dl.END)
    ap.add_argument('--limit-days', type=int, default=None, help='只跑前 N 个交易日(冒烟测试)')
    args = ap.parse_args()

    log('Step 1-2 分钟 → 日度因子 ...')
    daily = build_daily_panel(args.start, args.end, args.limit_days)

    log('Step 3-5 月度合成 ...')
    fct = build_monthly(daily)
    log(f'月度因子面板: {len(fct):,} 行 (月底 × 股票)')

    # Step 6: 对齐日频面板并前向填充(无前视)
    price = dl.load_price_panel(start=args.start, end=args.end,
                                cols=['close_adj', 'is_st', 'listed_days'])
    fct_full = fct.reindex(price.index).groupby(level='ts_code', sort=False).ffill()
    fct_full = fct_full.reindex(price.index)

    # 冒烟模式绝不写正式产物: 否则只跑 N 天的结果会把完整面板覆盖成一片 NaN
    out_path = FCT_OUT
    if args.limit_days:
        out_path = os.path.join(BASE, f'fct_df.smoke_{args.limit_days}d.parquet')
        log(f'⚠️ 冒烟模式(--limit-days {args.limit_days}): 不覆盖正式产物, 改写 {out_path}')
    tmp = out_path + '.tmp'
    fct_full.to_parquet(tmp)
    os.replace(tmp, out_path)          # 原子替换: 中途崩溃不会留下半个 parquet
    log(f'已保存 {out_path}: {fct_full.shape}, 非 NaN 占比 {fct_full.notna().mean().mean():.4f}')

    last = fct.index.get_level_values('trade_date').max()
    print(f'\n=== 最后一个月底({pd.Timestamp(last).date()}) 因子截面统计 ===')
    print(fct.loc[last].describe().loc[['mean', 'std']].T.round(4).to_string())


if __name__ == '__main__':
    main()
