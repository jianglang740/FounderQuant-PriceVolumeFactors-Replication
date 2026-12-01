# -*- coding: utf-8 -*-
"""
适度冒险因子构建
================
基于方正证券《成交量激增时刻蕴含的 alpha 信息——多因子选股系列研究之一》
(曹春晓, 2022-04-12)。

数据: <仓库根目录>/行情数据/minute/1min/year=YYYY/month=MM.parquet  (唯一数据源)
      取数入口为 pull_minute_amount.py (项目规范第九条), 只用连续竞价时段 09:31..15:00
      共 240 根 bar (剔除 09:30 开盘集合竞价与北交所盘后固定价格交易)

流水线 (规范第十条 的"分钟层 → 日度层 → 月度层"三层结构):
  Step 1  分钟层: 日内域取 09:32..14:59 (238 根, 剔除首末两根)
                  ΔV_t = V_t − V_{t−1},  r_t = C_t/C_{t−1} − 1
  Step 2  日度层: 激增时刻 = ΔV_t > mean(ΔV) + std(ΔV)   (当日 238 个 ΔV 算)
                  → 耀眼5分钟 = 激增分钟及其后 4 分钟
                  → 耀眼波动率 = 该 5 根分钟收益率的 std(ddof=1)
                  → 日耀眼波动率 = 当日全部完整窗口耀眼波动率的均值
                  → 日耀眼收益率 = 当日全部激增时刻的分钟收益率均值
                  → 适度日值 = |日值 − 当日全市场截面均值|
  Step 3  月度层: 个股自身过去 20 个交易日的适度日值
                  → 月均 / 月稳 → 月耀眼波动率 = (月均+月稳)/2, 月耀眼收益率同理
                  → 适度冒险 = (月耀眼波动率 + 月耀眼收益率)/2
  Step 4  月度因子前向填充(ffill)到日频, 与日频面板对齐 (无前视)

方向: 负向 (因子值越大, 未来收益越低).

运行:
  python factor_build_适度冒险.py                    # 全区间, 约 6-10 分钟
  python factor_build_适度冒险.py --limit-days 5     # 只跑前 5 个交易日(冒烟测试)
  python factor_build_适度冒险.py --domain 240       # 口径敏感性: 不剔首末两根
  python factor_build_适度冒险.py --dazzle 3         # 参数敏感性: 耀眼3分钟 (研报 §3.7)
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


BASE = os.path.dirname(_HERE)                 # 因子资产/适度冒险因子/
FCT_OUT = os.path.join(BASE, 'fct_df.parquet')

NBAR = 240      # 连续竞价分钟数 (09:31..15:00)
WIN = 20        # 月度窗口: 个股自身过去 20 个交易日
DAZZLE = 5      # 耀眼窗口长度: 激增时刻及其后 4 分钟

MINUTE_COLS = ['trade_date', 'ts_code', 'trade_time', 'vol', 'close']

# 因子列: 适度冒险(sdmx) = 月耀眼波动率(vol) 与 月耀眼收益率(ret) 等权
FCT_COLS = ['fct_vol_m', 'fct_vol_s', 'fct_vol',
            'fct_ret_m', 'fct_ret_s', 'fct_ret', 'fct_sdmx']
DAILY_COLS = ['Daily_vol', 'Daily_ret']


# ---------------------------------------------------------------------------
# 日度层内核: 当日的分钟量/价矩阵 → 日耀眼波动率 / 日耀眼收益率
# ---------------------------------------------------------------------------
def _ffill_rows(C):
    """沿 axis=1 前向填充; 行首的 NaN 保持 NaN。"""
    C = np.asarray(C, dtype=float)
    idx = np.where(np.isfinite(C), np.arange(C.shape[1]), 0)
    np.maximum.accumulate(idx, axis=1, out=idx)
    out = np.take_along_axis(C, idx, axis=1)
    # 行首 NaN 段: 前向填充会把第一个有效值复制到前面, 这里还原成 NaN
    first_valid = np.argmax(np.isfinite(C), axis=1)
    no_valid = ~np.isfinite(C).any(axis=1)
    lead = np.arange(C.shape[1])[None, :] < first_valid[:, None]
    out[lead] = np.nan
    out[no_valid] = np.nan
    return out


def daily_dazzle(V, C, first=1, last=238, dazzle=DAZZLE):
    """(n_stock, 240) 分钟量/价矩阵 → (日耀眼波动率, 日耀眼收益率)。

    first/last: 日内域的 0 基列区间（含两端），ΔV 与 r 定义在这 last−first+1 个分钟上，
    每个分钟都与它的**前一根** bar 比较（前一根可以落在域外，如 09:31）。
    主口径 first=1, last=238 即 09:32..14:59，共 238 个分钟。
    dazzle: 耀眼窗口长度（研报主口径 5，参数敏感性用 3/4）。

    缺失 bar: 音量记为 0（没有成交），价格前向填充；若当日价格全空则该行 NaN。
    当日无激增时刻、或窗口内收益率不可得 → 对应日度值为 NaN，由下游"整行全空才删"剔除。
    """
    n = V.shape[0]
    V = np.where(np.isfinite(V), V, 0.0)
    C = _ffill_rows(C)

    with np.errstate(invalid='ignore', divide='ignore'):
        dV = V[:, first:last + 1] - V[:, first - 1:last]
        r = C[:, first:last + 1] / C[:, first - 1:last] - 1.0
    m = dV.shape[1]                         # 参与统计的分钟数
    if m < dazzle:
        raise ValueError('日内域过短')

    # 激增阈值: 当日该股 ΔV 的 mean + 1×std(ddof=1)
    with np.errstate(invalid='ignore'):
        thr = dV.mean(axis=1, keepdims=True) + dV.std(axis=1, ddof=1, keepdims=True)
        mask = dV > thr                     # (n,m)
    mask &= np.isfinite(r)                  # 收益率不可得的分钟不算事件

    # 耀眼波动率: r 上长度 dazzle 的滑动样本标准差 (ddof=1), 只对窗口完整的起始位定义
    rv = np.isfinite(r)
    r0 = np.where(rv, r, 0.0)
    cs = np.cumsum(r0, axis=1)
    cs2 = np.cumsum(r0 * r0, axis=1)
    cv = np.cumsum(rv, axis=1)
    nstart = m - dazzle + 1
    if nstart > 0:
        s1 = cs[:, dazzle - 1:] - np.concatenate([np.zeros((n, 1)), cs[:, :nstart - 1]], axis=1)
        s2 = cs2[:, dazzle - 1:] - np.concatenate([np.zeros((n, 1)), cs2[:, :nstart - 1]], axis=1)
        cc = cv[:, dazzle - 1:] - np.concatenate([np.zeros((n, 1)), cv[:, :nstart - 1]], axis=1)
        var = np.maximum((s2 - s1 * s1 / dazzle) / (dazzle - 1.0), 0.0)
        winstd = np.sqrt(var)
        ok_win = (cc == dazzle) & np.isfinite(winstd)
        mask_vol = mask[:, :nstart] & ok_win
        cnt_v = mask_vol.sum(axis=1)
        day_vol = np.where(cnt_v > 0,
                           np.where(mask_vol, winstd, 0.0).sum(axis=1) / np.maximum(cnt_v, 1),
                           np.nan)
    else:
        day_vol = np.full(n, np.nan)

    cnt_r = mask.sum(axis=1)
    day_ret = np.where(cnt_r > 0,
                       np.where(mask, r, 0.0).sum(axis=1) / np.maximum(cnt_r, 1),
                       np.nan)
    return day_vol, day_ret


def build_daily_panel(start, end, limit_days=None, first=1, last=238, dazzle=DAZZLE):
    """遍历月份文件, 产出日度面板 (index=(trade_date, ts_code), 列 Daily_vol/Daily_ret)。

    返回 (daily, all_dates): all_dates 是被扫描到的全部交易日, 用于后面取"市场月末"。
    截面均值距离化在全部交易日算完后统一做 (只用当日截面)。
    """
    pieces = []
    dates_seen = []
    n_days = 0
    t_begin, t_end = pd.Timestamp(start), pd.Timestamp(end)
    for y, m, path in mp.iter_minute_months(start, end):
        minute = mp.load_minute_month(y, m, cols=MINUTE_COLS)
        minute = minute[(minute['trade_date'] >= t_begin) & (minute['trade_date'] < t_end)]
        if minute.empty:
            continue

        ids_all, codes_all = pd.factorize(minute['ts_code'], sort=True)
        codes_all = codes_all.to_numpy()
        dates_arr = minute['trade_date'].to_numpy()
        vol_arr = minute['vol'].to_numpy(dtype=float)
        close_arr = minute['close'].to_numpy(dtype=float)
        # 交易日分块边界: 之后逐日只做 numpy 切片
        bnd = np.concatenate(([0], np.flatnonzero(dates_arr[1:] != dates_arr[:-1]) + 1,
                              [len(dates_arr)]))

        for i in range(len(bnd) - 1):
            a, b = int(bnd[i]), int(bnd[i + 1])
            sub_codes, sub_ids = np.unique(ids_all[a:b], return_inverse=True)
            starts = np.concatenate(([0], np.flatnonzero(np.diff(sub_ids) != 0) + 1))
            lengths = np.diff(np.append(starts, len(sub_ids)))
            pos = np.arange(len(sub_ids)) - np.repeat(starts, lengths)
            if len(sub_ids) and pos.max() >= NBAR:
                raise ValueError(f'单只股票单日 bar 数超过 {NBAR}: {pos.max() + 1}')

            A_v = np.full((len(sub_codes), NBAR), np.nan)
            A_c = np.full((len(sub_codes), NBAR), np.nan)
            A_v[sub_ids, pos] = vol_arr[a:b]
            A_c[sub_ids, pos] = close_arr[a:b]
            dv, dr = daily_dazzle(A_v, A_c, first, last, dazzle)

            pieces.append(pd.DataFrame({'ts_code': codes_all[sub_codes],
                                        'trade_date': dates_arr[a],
                                        'DailyRaw_vol': dv,
                                        'DailyRaw_ret': dr}))
            dates_seen.append(dates_arr[a])
            n_days += 1
            if limit_days and n_days >= limit_days:
                break
        log(f'{y}-{m:02d}: 累计 {n_days} 个交易日, 日度行数 {sum(len(p) for p in pieces):,}')
        if limit_days and n_days >= limit_days:
            break

    daily = pd.concat(pieces, ignore_index=True)

    # Step 2e: 适度日值 = |日值 − 当日全市场截面均值| (只用当日数据)
    for raw, out in (('DailyRaw_vol', 'Daily_vol'), ('DailyRaw_ret', 'Daily_ret')):
        daily[out] = (daily[raw] - daily.groupby('trade_date')[raw].transform('mean')).abs()

    n_all = len(daily)
    daily = daily.set_index(['trade_date', 'ts_code']).sort_index()
    before = len(daily)
    daily = daily.dropna(subset=DAILY_COLS, how='all')   # 规范第十条 6): 整行全空才删
    log(f'日度因子面板: {len(daily):,} 行 (原始 {n_all:,}, 删 {before - len(daily):,} 行当日无激增)')
    return daily[DAILY_COLS], sorted(set(dates_seen))


# ---------------------------------------------------------------------------
# 月度层
# ---------------------------------------------------------------------------
def build_monthly(daily, all_dates):
    """日度面板 → 月度因子面板 (7 列), index=(trade_date, ts_code)。"""
    long = daily.reset_index().sort_values(['ts_code', 'trade_date'])
    long = long.set_index(['ts_code', 'trade_date'])
    g = long.groupby(level='ts_code', sort=False)

    # 规范第十条 4): 窗口按个股自身的交易日序列推进, 不按市场日历
    rmean_v = g['Daily_vol'].rolling(WIN).mean().reset_index(level=0, drop=True)
    rstd_v = g['Daily_vol'].rolling(WIN).std().reset_index(level=0, drop=True)
    rmean_r = g['Daily_ret'].rolling(WIN).mean().reset_index(level=0, drop=True)
    rstd_r = g['Daily_ret'].rolling(WIN).std().reset_index(level=0, drop=True)
    log('20 日滚动 均/稳 完成')

    # 规范第十条 5): 市场月末 = 全市场交易日历上每个月的最后一个交易日
    dates = pd.Index(all_dates).sort_values()
    month_end = pd.Series(dates, index=dates).groupby(dates.to_period('M')).max().to_numpy()
    is_mend = rmean_v.index.get_level_values('trade_date').isin(set(month_end))
    log(f'月度时点: {len(month_end)} 个月底')

    fct = pd.DataFrame(index=rmean_v.index[is_mend])
    fct['fct_vol_m'] = rmean_v[is_mend]
    fct['fct_vol_s'] = rstd_v[is_mend]
    fct['fct_ret_m'] = rmean_r[is_mend]
    fct['fct_ret_s'] = rstd_r[is_mend]
    # 研报原文 "将'月均耀眼波动率'与'月稳耀眼波动率'等权合成"
    fct['fct_vol'] = (fct['fct_vol_m'] + fct['fct_vol_s']) / 2.0
    fct['fct_ret'] = (fct['fct_ret_m'] + fct['fct_ret_s']) / 2.0
    fct['fct_sdmx'] = (fct['fct_vol'] + fct['fct_ret']) / 2.0

    fct = fct.swaplevel(0, 1).sort_index()
    return fct[FCT_COLS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--start', default=dl.START)
    ap.add_argument('--end', default=dl.END)
    ap.add_argument('--limit-days', type=int, default=None, help='只跑前 N 个交易日(冒烟测试)')
    ap.add_argument('--domain', type=int, choices=[238, 240], default=238,
                    help='日内域: 238=09:32-14:59(剔首末两根, 研报字面, 默认); 240=09:31-15:00(敏感性)')
    ap.add_argument('--dazzle', type=int, choices=[3, 4, 5], default=5,
                    help='耀眼窗口长度: 5=激增时刻后 4 分钟(研报主口径, 默认); 3/4=研报 §3.7 参数敏感性')
    args = ap.parse_args()

    first, last = (1, 238) if args.domain == 238 else (1, 239)

    log('Step 1-2 分钟 → 日度因子 ...')
    daily, all_dates = build_daily_panel(args.start, args.end, args.limit_days,
                                         first, last, args.dazzle)

    log('Step 3 月度合成 ...')
    fct = build_monthly(daily, all_dates)
    log(f'月度因子面板: {len(fct):,} 行 (月底 × 股票)')

    # Step 4: 对齐日频面板并前向填充(无前视)
    price = dl.load_price_panel(start=args.start, end=args.end,
                                cols=['close_adj', 'is_st', 'listed_days'])
    fct_full = fct.reindex(price.index).groupby(level='ts_code', sort=False).ffill()
    fct_full = fct_full.reindex(price.index)

    # 冒烟模式绝不写正式产物: 否则只跑 N 天的结果会把完整面板覆盖成一片 NaN
    out_path = FCT_OUT
    if args.limit_days:
        out_path = os.path.join(BASE, f'fct_df.smoke_{args.limit_days}d.parquet')
        log(f'⚠️ 冒烟模式(--limit-days {args.limit_days}): 不覆盖正式产物, 改写 {out_path}')
    elif args.domain != 238:
        out_path = os.path.join(BASE, f'fct_df.domain_{args.domain}.parquet')
        log(f'⚠️ 非默认口径(--domain {args.domain}): 不覆盖正式产物, 改写 {out_path}')
    elif args.dazzle != 5:
        out_path = os.path.join(BASE, f'fct_df.dazzle_{args.dazzle}.parquet')
        log(f'⚠️ 非默认口径(--dazzle {args.dazzle}): 不覆盖正式产物, 改写 {out_path}')
    tmp = out_path + '.tmp'
    fct_full.to_parquet(tmp)
    os.replace(tmp, out_path)          # 原子替换: 中途崩溃不会留下半个 parquet
    log(f'已保存 {out_path}: {fct_full.shape}, 非 NaN 占比 {fct_full.notna().mean().mean():.4f}')

    last = fct.index.get_level_values('trade_date').max()
    print(f'\n=== 最后一个月底({pd.Timestamp(last).date()}) 因子截面统计 ===')
    print(fct.loc[last].describe().loc[['mean', 'std']].T.round(6).to_string())


if __name__ == '__main__':
    main()
