# -*- coding: utf-8 -*-
"""
待著而救因子构建
================
基于方正证券《大单成交后的跟随效应与"待著而救"因子——多因子选股系列研究之十一》
(曹春晓, 2023-06)。

数据: <仓库根目录>/行情数据/minute/1min/year=YYYY/month=MM.parquet  (唯一数据源)
      取数入口为 pull_minute_amount.py (项目规范第九条), 只用连续竞价时段 09:31..15:00
      共 240 根 bar (剔除 09:30 开盘集合竞价与北交所盘后固定价格交易)

流水线 (规范第十条 的"分钟层 → 日度层 → 月度层"三层结构):
  Step 1  分钟层: 每股每日取 09:46..15:00 的 225 根分钟成交量
  Step 2  日度层: 当日成交量最大的 10 个分钟 = 海量时刻
                  → 间隔 >5 分钟的逐步保留 = 优势时刻
                  → 跟随系数 = 其后 5 分钟量之和 / 优势时刻那 1 分钟量
                  → 日跟随系数 = 当日各优势时刻跟随系数的算术平均
  Step 3  月度层: 每月末回溯个股自身过去 20 个交易日的日跟随系数
                  → 月均(mean) / 月稳(std) → 等权合成 (月均 + 月稳) / 2
  Step 4  月度因子前向填充(ffill)到日频, 与日频面板对齐 (无前视)

运行:
  python factor_build_待著而救.py                  # 全区间, 约 6 分钟
  python factor_build_待著而救.py --limit-days 5   # 只跑前 5 个交易日(冒烟测试)
  python factor_build_待著而救.py --rule greedy    # 口径敏感性: 改写 fct_df.rule_greedy_clip.parquet
  python factor_build_待著而救.py --tail drop_close  # 口径敏感性: 改写 fct_df.rule_adjacent_drop_close.parquet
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


BASE = os.path.dirname(_HERE)                 # 因子资产/待著而救因子/
FCT_OUT = os.path.join(BASE, 'fct_df.parquet')

NBAR = 240      # 连续竞价分钟数 (09:31..15:00)
DROP = 15       # 剔除开盘前 15 分钟 (09:31..09:45), 日内区间从 09:46 起
TOPK = 10       # 海量时刻个数
GAP = 5         # 相邻海量时刻间隔 >5 分钟才算独立事件
FOLLOW = 5      # 跟随窗口长度 (优势时刻之后连续 5 分钟)
WIN = 20        # 月度窗口: 个股自身过去 20 个交易日

MINUTE_COLS = ['trade_date', 'ts_code', 'trade_time', 'vol']

# 命名 = 因子名拼音首字母: 待(d)著(z)而(e)救(j) → dzej
FCT_COLS = ['fct_dzej_mean', 'fct_dzej_std', 'fct_dzej']
DAILY_COLS = ['Daily_FC']


# ---------------------------------------------------------------------------
# 日度层内核: 单个交易日的分钟成交量矩阵 → 日跟随系数
# ---------------------------------------------------------------------------
def daily_follow_ratio(A_vol, rule='adjacent', tail='clip'):
    """(n_stock, 240) 分钟成交量矩阵 → 日跟随系数 (n_stock,) 与优势时刻数。

    缺失的分钟(bar 不存在)按"无成交"填 0: 缺少的 bar 本来就没有任何成交,
    对"当日成交量最大的 10 个分钟"与跟随窗口求和都不贡献。
    全日停牌(满 240 根零成交量)的股票会被"优势时刻成交量 > 0"这一条整体排除,
    结果为 NaN, 由下游的"整行全空才删"剔除。
    """
    n = A_vol.shape[0]
    V = np.where(np.isnan(A_vol), 0.0, A_vol)          # 缺失 bar 视为无成交
    Vk = V[:, DROP:]                                    # 日内区间 09:46..15:00 (225 根)

    # Step 2a 海量时刻: 当日成交量最大的 10 个分钟
    #   稳定排序: 成交量并列时取时间更早者 (与研报"时间上相对领先"的设定一致)
    order = np.argsort(-Vk, axis=1, kind='stable')[:, :TOPK]
    p = np.sort(order + DROP, axis=1)                   # 换回 0..239 的位置, 按时间从早到晚
    own = np.take_along_axis(V, p, axis=1)              # 各海量时刻那 1 分钟的量

    # Step 2b 优势时刻: 与"前一个海量时刻"间隔 >5 分钟才保留, 否则视为上一个事件
    #   引发的跟随交易而剔除 (研报字面口径 adjacent, 见文档 §3.3 / §7.3)
    kept = np.zeros_like(p, dtype=bool)
    kept[:, 0] = True
    last = p[:, 0].copy()
    for j in range(1, TOPK):
        gap = p[:, j] - last
        kj = gap > GAP
        kept[:, j] = kj
        # adjacent: 始终与前一个海量时刻比较; greedy: 与上一个"保留"的优势时刻比较
        last = p[:, j] if rule == 'adjacent' else np.where(kj, p[:, j], last)

    # Step 2c 跟随系数 = 紧随其后的 5 分钟量之和 / 优势时刻那 1 分钟量
    cs = np.cumsum(V, axis=1)                           # 前缀和, O(1) 求 5 分钟窗口和
    endc = np.minimum(p + FOLLOW, NBAR - 1)             # 距收盘不足 5 分钟则截断到 15:00
    vol_follow = (np.take_along_axis(cs, endc, axis=1)
                  - np.take_along_axis(cs, p, axis=1))
    with np.errstate(invalid='ignore', divide='ignore'):
        ratio = vol_follow / own                        # own == 0 时由 valid 排除

    valid = kept & (own > 0)                            # 无量(一字板)事件剔除
    if tail == 'drop_close':
        # 口径变体: 优势时刻恰在最后一根时, 跟随窗口为空, 无法度量 —— 剔除该事件,
        # 而不是把"不可测"记成 0 (会系统性拉低该股当日的日跟随系数)
        valid &= (p < NBAR - 1)
    cnt = valid.sum(axis=1)
    with np.errstate(invalid='ignore'):
        day = np.where(cnt > 0,
                       np.where(valid, ratio, 0.0).sum(axis=1) / np.maximum(cnt, 1),
                       np.nan)
    return day, kept.sum(axis=1), cnt


def build_daily_panel(start, end, limit_days=None, rule='adjacent', tail='clip'):
    """遍历月份文件, 产出日度因子面板 (index=(trade_date, ts_code), 列 Daily_FC)。

    返回 (daily, all_dates): all_dates 是被扫描到的全部交易日, 用于后面取"市场月末"。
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

            A = np.full((len(sub_codes), NBAR), np.nan)
            A[sub_ids, pos] = vol_arr[a:b]
            day_fc, n_adv, n_used = daily_follow_ratio(A, rule, tail)

            fac = pd.DataFrame({'ts_code': codes_all[sub_codes],
                                'trade_date': dates_arr[a],
                                'Daily_FC': day_fc,
                                'N_Adv': n_adv,
                                'N_Used': n_used})
            pieces.append(fac)
            dates_seen.append(dates_arr[a])
            n_days += 1
            if limit_days and n_days >= limit_days:
                break
        log(f'{y}-{m:02d}: 累计 {n_days} 个交易日, 日度行数 {sum(len(p) for p in pieces):,}')
        if limit_days and n_days >= limit_days:
            break

    daily = pd.concat(pieces, ignore_index=True)
    n_all = len(daily)
    daily = daily.set_index(['trade_date', 'ts_code']).sort_index()
    # 规范第十条 6): 整行全空才删。本因子日度层只有 Daily_FC 一列, 即剔除"当日无有效优势时刻"
    before = len(daily)
    daily = daily.dropna(subset=DAILY_COLS, how='all')
    log(f'日度因子面板: {len(daily):,} 行 (原始 {n_all:,}, '
        f'删 {before - len(daily):,} 行当日无有效优势时刻)')
    return daily, sorted(set(dates_seen))


# ---------------------------------------------------------------------------
# 月度层
# ---------------------------------------------------------------------------
def build_monthly(daily, all_dates):
    """日度面板 → 月度因子面板 (3 列), index=(trade_date, ts_code)。"""
    long = daily[DAILY_COLS].reset_index().sort_values(['ts_code', 'trade_date'])
    long = long.set_index(['ts_code', 'trade_date'])
    g = long.groupby(level='ts_code', sort=False)

    # 规范第十条 4): 窗口按个股自身的交易日序列推进, 不按市场日历
    rmean = g['Daily_FC'].rolling(WIN).mean().reset_index(level=0, drop=True)
    rstd = g['Daily_FC'].rolling(WIN).std().reset_index(level=0, drop=True)
    log('20 日滚动 均/稳 完成')

    # 规范第十条 5): 市场月末 = 全市场交易日历上每个月的最后一个交易日
    dates = pd.Index(all_dates).sort_values()
    month_end = pd.Series(dates, index=dates).groupby(dates.to_period('M')).max().to_numpy()
    is_mend = rmean.index.get_level_values('trade_date').isin(set(month_end))
    log(f'月度时点: {len(month_end)} 个月底')

    fct = pd.DataFrame(index=rmean.index[is_mend])
    fct['fct_dzej_mean'] = rmean[is_mend]
    fct['fct_dzej_std'] = rstd[is_mend]
    # 等权合成 (研报原文 "最后再将二者等权合成为'待著而救'因子");
    # 两者同为无量纲倍数, 直接等权, 不再做截面标准化 (见文档 §3.6)
    fct['fct_dzej'] = (fct['fct_dzej_mean'] + fct['fct_dzej_std']) / 2.0

    fct = fct.swaplevel(0, 1).sort_index()
    return fct[FCT_COLS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--start', default=dl.START)
    ap.add_argument('--end', default=dl.END)
    ap.add_argument('--limit-days', type=int, default=None, help='只跑前 N 个交易日(冒烟测试)')
    ap.add_argument('--tail', choices=['clip', 'drop_close'], default='clip',
                    help='最后一根(15:00)的处理: clip=跟随窗口截断为空则记 0(研报字面, 默认); '
                         'drop_close=窗口为空的优势时刻剔除(仅口径敏感性)')
    ap.add_argument('--rule', choices=['adjacent', 'greedy'], default='adjacent',
                    help='优势时刻筛选口径: adjacent=与前一个海量时刻比(研报字面, 默认); '
                         'greedy=与上一个保留的优势时刻比(仅用于口径敏感性)')
    args = ap.parse_args()

    log('Step 1-2 分钟 → 日度因子 ...')
    daily, all_dates = build_daily_panel(args.start, args.end, args.limit_days,
                                        args.rule, args.tail)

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
    elif (args.rule, args.tail) != ('adjacent', 'clip'):
        out_path = os.path.join(BASE, f'fct_df.rule_{args.rule}_{args.tail}.parquet')
        log(f'⚠️ 非默认口径(--rule {args.rule} --tail {args.tail}): 不覆盖正式产物, 改写 {out_path}')
    tmp = out_path + '.tmp'
    fct_full.to_parquet(tmp)
    os.replace(tmp, out_path)          # 原子替换: 中途崩溃不会留下半个 parquet
    log(f'已保存 {out_path}: {fct_full.shape}, 非 NaN 占比 {fct_full.notna().mean().mean():.4f}')

    last = fct.index.get_level_values('trade_date').max()
    print(f'\n=== 最后一个月底({pd.Timestamp(last).date()}) 因子截面统计 ===')
    print(fct.loc[last].describe().loc[['mean', 'std']].T.round(4).to_string())


if __name__ == '__main__':
    main()
