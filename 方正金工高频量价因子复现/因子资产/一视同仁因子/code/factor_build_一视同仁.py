# -*- coding: utf-8 -*-
"""
一视同仁因子构建
================
基于方正证券《成交量激增与骤降时刻的对称性与"一视同仁"因子构建——多因子选股系列研究之十八》
(曹春晓, 2024-05-23)。

数据: <仓库根目录>/行情数据/minute/1min/year=YYYY/month=MM.parquet  (唯一数据源)
      取数入口为 pull_minute_amount.py (项目规范第九条), 只用连续竞价时段 09:31..15:00
      共 240 根 bar (剔除 09:30 开盘集合竞价与北交所盘后固定价格交易)

流水线 (规范第十条 的"分钟层 → 日度层 → 月度层"三层结构):
  Step 1  分钟层: 日内域取 09:32..14:59 (238 根, 剔除首末两根)
                  → "正量序列": 域内成交量 > 0 的分钟按时间重排 (Box-Cox 要求严格正)
  Step 2  日度层: 对正量序列逐股逐日做 Box-Cox (MLE 估 λ), 取相邻正量分钟的变换值之差
                  ΔV*_k = y_k − y_{k−1}, 事件定位在"后一正量分钟"的真实列位
                  → 激增时刻: ΔV* > mean(ΔV*) + std(ΔV*) (当日样本矩, ddof=1)
                  → 骤降时刻: ΔV* < mean(ΔV*) − std(ΔV*)   (对称阈值)
                  → 波动公平度 = |mean(耀眼5分钟波动率) − mean(黯淡5分钟波动率)|
                  → 收益公平度 = |mean(激增时刻分钟收益) − mean(骤降时刻分钟收益)|
                  → 日波动公平收益率 = 日内收益率 × 波动公平度; 收益侧同理
  Step 3  月度层: 个股自身过去 20 个交易日的日公平收益率均值
                  → 波动公平因子 / 收益公平因子
                  → 一视同仁 = (波动公平 + 收益公平)/2
  Step 4  月度因子前向填充(ffill)到日频, 与日频面板对齐 (无前视)

方向: 负向 (因子值越大, 未来收益越低).

运行:
  python factor_build_一视同仁.py                   # 全区间, 实测约 18 分钟
  python factor_build_一视同仁.py --limit-days 5    # 只跑前 5 个交易日(冒烟测试)
  python factor_build_一视同仁.py --domain 240      # 口径敏感性: 不剔首末两根
  python factor_build_一视同仁.py --window 4        # 口径敏感性: 耀眼 4 分钟
  python factor_build_一视同仁.py --no-boxcox       # 对照实验: 不做 Box-Cox
"""

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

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


BASE = os.path.dirname(_HERE)                 # 因子资产/一视同仁因子/
FCT_OUT = os.path.join(BASE, 'fct_df.parquet')

NBAR = 240      # 连续竞价分钟数 (09:31..15:00)
WIN = 20        # 月度窗口: 个股自身过去 20 个交易日
WINDOW = 5      # 耀眼/黯淡窗口长度: 事件分钟及其后 4 分钟
DOMAIN = 238    # 日内域: 09:32..14:59

MINUTE_COLS = ['trade_date', 'ts_code', 'trade_time', 'vol', 'close']

# 因子列: 一视同仁(ysrt) = 波动公平(volfair) 与 收益公平(retfair) 等权
FCT_COLS = ['fct_volfair', 'fct_retfair', 'fct_ysrt']
DAILY_COLS = ['Daily_volfair', 'Daily_retfair']

# Box-Cox 的 λ 网格: [-2, 2] 步长 0.1 共 41 点 (0.0 恰在 index 20)
# 用 arange/10 而非 linspace, 保证 0 是精确的 0.0 (linspace 的 0 可能是 4e-16, 会把 (x^λ-1)/λ 炸掉)
BC_GRID = np.arange(-20, 21) / 10.0
BC_ZIDX = 20
BC_NZ = np.where(BC_GRID == 0.0, 1.0, BC_GRID)
BC_CHUNK = 256          # 每次向量化处理的股票-日行数
BC_WORKERS = 4          # Box-Cox 分块并行线程数 (numpy ufunc 释放 GIL; 4 线程约 2.4× 加速)


# ---------------------------------------------------------------------------
# 日度层内核
# ---------------------------------------------------------------------------
def _ffill_rows(C):
    """沿 axis=1 前向填充; 行首的 NaN 保持 NaN。"""
    C = np.asarray(C, dtype=float)
    idx = np.where(np.isfinite(C), np.arange(C.shape[1]), 0)
    np.maximum.accumulate(idx, axis=1, out=idx)
    out = np.take_along_axis(C, idx, axis=1)
    first_valid = np.argmax(np.isfinite(C), axis=1)
    no_valid = ~np.isfinite(C).any(axis=1)
    lead = np.arange(C.shape[1])[None, :] < first_valid[:, None]
    out[lead] = np.nan
    out[no_valid] = np.nan
    return out


def _bc_chunk(x):
    """一块股票的 Box-Cox MLE。x: (r, m), 负量/缺 bar 已置 NaN。

    返回 (λ, 有效正量个数)。剖面似然
        ℓ(λ) = (λ−1)·Σln x − (n/2)·ln(SSE(λ)/n),  y=(x^λ−1)/λ
    在网格上取极大, 再用相邻三点做抛物线一步精化。
    SSE 必须对"去均值后的 y"求和 —— 直接用 Σy² − (Σy)²/n 在极端 λ 下会因
    灾难性抵消把 SSE 算成 0 甚至负数, 使 ℓ(λ) 在边界处虚高 (实测 λ 会被拉到 −1.94)。
    """
    e = np.isfinite(x)
    cnt = e.sum(axis=1)
    L = np.where(e, np.log(np.where(e, x, 1.0)), 0.0)
    E = np.exp(L[:, :, None] * BC_GRID[None, None, :])          # (r, m, K)
    Y = (E - 1.0) / BC_NZ[None, None, :]
    Y[:, :, BC_ZIDX] = L                                        # λ=0 → ln x
    Y = np.where(e[:, :, None], Y, 0.0)
    Ym = Y.sum(axis=1, keepdims=True) / np.maximum(cnt, 1)[:, None, None]
    D = np.where(e[:, :, None], Y - Ym, 0.0)
    sse = (D * D).sum(axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        llf = ((BC_GRID[None, :] - 1.0) * L.sum(axis=1)[:, None]
               - (cnt[:, None] / 2.0) * np.log(sse / cnt[:, None]))
    bad = (cnt < 2) | ~np.isfinite(llf).any(axis=1)
    llf[bad] = -np.inf
    k = np.argmax(llf, axis=1)
    lam = BC_GRID[k].copy()

    # 抛物线一步精化 (等距网格, h=0.1): 顶点 = λ_k − h·(f₊−f₋)/(2(f₋−2f₀+f₊))
    r = np.arange(len(k))
    kk = np.clip(k, 1, BC_GRID.size - 2)
    with np.errstate(invalid='ignore'):
        f0, f1, f2 = llf[r, kk - 1], llf[r, kk], llf[r, kk + 1]
        den = f0 - 2.0 * f1 + f2
        ok = (k >= 1) & (k <= BC_GRID.size - 2) & np.isfinite(den) & (np.abs(den) > 1e-15)
        adj = np.where(ok, -0.1 * (f2 - f0) / (2.0 * np.where(ok, den, 1.0)), 0.0)
        lam = np.clip(np.where(ok, lam + np.clip(adj, -0.1, 0.1), lam),
                      BC_GRID[kk - 1], BC_GRID[kk + 1])

    # ---- 第二级: 在 λ₁ ± 0.02 的局部三点上再做一次抛物线 ----
    # 步长 0.1 的一次精化残差约 5e-3; 实测它有 ~1% 的股票-日会把某个 ΔV* 推过
    # mean±std 阈值, 使当日公平度跳变。局部再精化把 λ 误差压到 1e-4 量级, 成本仅 +10%。
    H = 0.02
    lam_loc = lam[:, None] + np.array([-H, 0.0, H])[None, :]        # (r,3)
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        E2 = np.exp(L[:, :, None] * lam_loc[:, None, :])            # (r,m,3)
        Y2 = (E2 - 1.0) / np.where(np.abs(lam_loc) < 1e-12, 1.0, lam_loc)[:, None, :]
    nz2 = np.abs(lam_loc) < 1e-12
    Y2 = np.where(nz2[:, None, :], L[:, :, None], Y2)
    Y2 = np.where(e[:, :, None], Y2, 0.0)
    Ym2 = Y2.sum(axis=1, keepdims=True) / np.maximum(cnt, 1)[:, None, None]
    D2 = np.where(e[:, :, None], Y2 - Ym2, 0.0)
    sse2 = (D2 * D2).sum(axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        llf2 = ((lam_loc - 1.0) * L.sum(axis=1)[:, None]
                - (cnt[:, None] / 2.0) * np.log(sse2 / cnt[:, None]))
        g0, g1, g2 = llf2[:, 0], llf2[:, 1], llf2[:, 2]
        den2 = g0 - 2.0 * g1 + g2
        ok2 = np.isfinite(den2) & (np.abs(den2) > 1e-15) & ~bad
        lam = np.where(ok2, np.clip(lam - H * (g2 - g0) / (2.0 * np.where(ok2, den2, 1.0)),
                                    -2.0, 2.0), lam)
    return np.where(bad, np.nan, lam), cnt


def boxcox_lambda(vd):
    """(n, m) 日内成交量矩阵 → 逐行 Box-Cox MLE λ (无效行 NaN)。分块 + 多线程。"""
    x = np.where(vd > 0, vd, np.nan)
    n = x.shape[0]
    lam = np.empty(n)
    slices = [(s, min(s + BC_CHUNK, n)) for s in range(0, n, BC_CHUNK)]

    def work(iv):
        return iv[0], _bc_chunk(x[iv[0]:iv[1]])[0]

    if BC_WORKERS > 1 and len(slices) > 1:
        with ThreadPoolExecutor(BC_WORKERS) as ex:
            res = list(ex.map(work, slices))
    else:
        res = [work(iv) for iv in slices]
    for s, v in res:
        lam[s:s + len(v)] = v
    return lam


def _window_std(r, win, n):
    """r: (n, m) 分钟收益率 → (n, m−win+1) 各完整窗口的样本标准差(ddof=1), 及有效标记。"""
    m = r.shape[1]
    ns = m - win + 1
    if ns <= 0:
        return None, None
    ok = np.isfinite(r)
    r0 = np.where(ok, r, 0.0)
    cs = np.cumsum(r0, axis=1)
    cs2 = np.cumsum(r0 * r0, axis=1)
    cv = np.cumsum(ok, axis=1)
    pad = lambda A: np.concatenate([np.zeros((n, 1)), A[:, :ns - 1]], axis=1)
    s1 = cs[:, win - 1:] - pad(cs)
    s2 = cs2[:, win - 1:] - pad(cs2)
    c1 = cv[:, win - 1:] - pad(cv)
    var = np.maximum((s2 - s1 * s1 / win) / (win - 1.0), 0.0)
    ws = np.sqrt(var)
    return ws, (c1 == win) & np.isfinite(ws)


def daily_fair(V, C, first=1, last=238, win=WINDOW, use_boxcox=True):
    """(n_stock, 240) 分钟量/价矩阵 → (日波动公平度, 日收益公平度)。

    日内域 first..last 为 0 基列区间（含两端）, 主口径 1..238 即 09:32..14:59 共 238 根。
    事件与窗口都在这 238 个分钟上定义。

    缺失 bar: 音量记 0（无成交, 不进正量序列）；价格前向填充。
    当日只要有一侧（激增或骤降）没有事件 → 两个公平度都为 NaN, 由下游"整行全空才删"剔除。
    """
    n = V.shape[0]
    V = np.where(np.isfinite(V), V, 0.0)
    C = _ffill_rows(C)
    with np.errstate(invalid='ignore', divide='ignore'):
        r = C[:, first:last + 1] / C[:, first - 1:last] - 1.0
    vd = V[:, first:last + 1]
    m = vd.shape[1]

    ws, wok = _window_std(r, win, n)

    # ---- 正量序列: 逐列标出"前一个正量分钟"的列位 ----
    pos = vd > 0
    ii = np.broadcast_to(np.arange(m, dtype=np.int64), vd.shape)
    prev = np.maximum.accumulate(
        np.concatenate([np.full((n, 1), -1, dtype=np.int64), np.where(pos, ii, -1)[:, :-1]], axis=1),
        axis=1)
    ev = pos & (prev >= 0)                       # 事件落在"后一正量分钟"
    safe_prev = np.maximum(prev, 0)

    # ---- 变换值 (Box-Cox 或原始量) ----
    with np.errstate(invalid='ignore', divide='ignore', over='ignore'):
        if use_boxcox:
            lam = boxcox_lambda(vd)
            x0 = np.where(pos, vd, 1.0)
            bc = np.where(lam[:, None] == 0.0, np.log(x0), (np.power(x0, lam[:, None]) - 1.0) / lam[:, None])
        else:
            lam = np.ones(n)                      # λ=1 时 Box-Cox 退化为 x−1, 差分与原始量相同
            bc = np.where(pos, vd, np.nan)
    bc = np.where(pos, bc, np.nan)

    dv = np.where(ev, bc - np.take_along_axis(bc, safe_prev, axis=1), np.nan)

    # ---- 当日 ΔV* 的均值 / 标准差 (ddof=1) ----
    cnt = ev.sum(axis=1).astype(float)
    mu = np.where(ev, dv, 0.0).sum(axis=1) / np.maximum(cnt, 1)
    dev = np.where(ev, dv - mu[:, None], 0.0)
    sd = np.sqrt((dev * dev).sum(axis=1) / np.maximum(cnt - 1.0, 1.0))
    ok_stat = (cnt >= 3) & np.isfinite(sd) & (sd > 0) & np.isfinite(lam)

    hi = ev & (dv > mu[:, None] + sd[:, None])
    lo = ev & (dv < mu[:, None] - sd[:, None])
    both = ok_stat & hi.any(axis=1) & lo.any(axis=1)

    # ---- 波动侧: 只取窗口完整的起始位 ----
    ns = ws.shape[1] if ws is not None else 0
    hi_v = hi[:, :ns] & wok
    lo_v = lo[:, :ns] & wok
    nh, nl = hi_v.sum(axis=1), lo_v.sum(axis=1)
    sum_h = np.where(hi_v, ws, 0.0).sum(axis=1)
    sum_l = np.where(lo_v, ws, 0.0).sum(axis=1)
    can_v = (nh > 0) & (nl > 0)
    vol_fair = np.where(can_v, np.abs(sum_h / np.maximum(nh, 1) - sum_l / np.maximum(nl, 1)), np.nan)

    # ---- 收益侧: 事件分钟本身的分钟收益率 ----
    r_ok = np.isfinite(r)
    hi_r = hi & r_ok
    lo_r = lo & r_ok
    nh2, nl2 = hi_r.sum(axis=1), lo_r.sum(axis=1)
    can_r = (nh2 > 0) & (nl2 > 0)
    mh = np.where(hi_r, r, 0.0).sum(axis=1) / np.maximum(nh2, 1)
    ml = np.where(lo_r, r, 0.0).sum(axis=1) / np.maximum(nl2, 1)
    ret_fair = np.where(can_r, np.abs(mh - ml), np.nan)

    vol_fair = np.where(both & can_v, vol_fair, np.nan)
    ret_fair = np.where(both & can_r, ret_fair, np.nan)
    return vol_fair, ret_fair


def build_daily_panel(start, end, limit_days=None, first=1, last=238, win=WINDOW,
                      use_boxcox=True):
    """遍历月份文件, 产出日度面板 (index=(trade_date, ts_code), 列 Daily_volfair/Daily_retfair)。"""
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

            A_v = np.full((len(sub_codes), NBAR), np.nan)
            A_c = np.full((len(sub_codes), NBAR), np.nan)
            A_v[sub_ids, posn] = vol_arr[a:b]
            A_c[sub_ids, posn] = close_arr[a:b]
            vf, rf = daily_fair(A_v, A_c, first, last, win, use_boxcox)

            pieces.append(pd.DataFrame({'ts_code': codes_all[sub_codes],
                                        'trade_date': dates_arr[a],
                                        'vol_fair': vf,
                                        'ret_fair': rf}))
            dates_seen.append(dates_arr[a])
            n_days += 1
            if limit_days and n_days >= limit_days:
                break
        log(f'{y}-{m:02d}: 累计 {n_days} 个交易日, 日度行数 {sum(len(p) for p in pieces):,}')
        if limit_days and n_days >= limit_days:
            break

    daily = pd.concat(pieces, ignore_index=True)
    n_all = len(daily)

    # ---- 日内收益率: 当日 close/open − 1 (未复权原始价, 同一日两价同一口径) ----
    price = dl.load_price_panel(start=start, end=end, cols=['open', 'close'], verbose=False)
    price = price.reset_index()
    price['ret_day'] = price['close'] / price['open'] - 1.0
    daily = daily.merge(price[['trade_date', 'ts_code', 'ret_day']],
                        on=['trade_date', 'ts_code'], how='left')
    del price

    daily['Daily_volfair'] = daily['ret_day'] * daily['vol_fair']
    daily['Daily_retfair'] = daily['ret_day'] * daily['ret_fair']
    daily = daily.set_index(['trade_date', 'ts_code']).sort_index()[DAILY_COLS]

    # 规范第十条 6): 该日全部日度列皆空才删这一行
    daily = daily.dropna(subset=DAILY_COLS, how='all')
    log(f'日度因子面板: {len(daily):,} 行 (原始 {n_all:,}, 删 {n_all - len(daily):,} 行)')
    return daily, sorted(set(dates_seen))


# ---------------------------------------------------------------------------
# 月度层
# ---------------------------------------------------------------------------
def build_monthly(daily, all_dates, win=WIN):
    """日度面板 → 月度因子面板 (3 列), index=(trade_date, ts_code)。"""
    long = daily.reset_index().sort_values(['ts_code', 'trade_date'])
    long = long.set_index(['ts_code', 'trade_date'])
    g = long.groupby(level='ts_code', sort=False)

    # 规范第十条 4): 窗口按个股自身的交易日序列推进, 不按市场日历
    r_mean_v = g['Daily_volfair'].rolling(win).mean().reset_index(level=0, drop=True)
    r_mean_r = g['Daily_retfair'].rolling(win).mean().reset_index(level=0, drop=True)
    log(f'{win} 日滚动均值完成')

    # 规范第十条 5): 市场月末 = 全市场交易日历上每个月的最后一个交易日
    dates = pd.Index(all_dates).sort_values()
    month_end = pd.Series(dates, index=dates).groupby(dates.to_period('M')).max().to_numpy()
    is_mend = r_mean_v.index.get_level_values('trade_date').isin(set(month_end))
    log(f'月度时点: {len(month_end)} 个月底')

    fct = pd.DataFrame(index=r_mean_v.index[is_mend])
    fct['fct_volfair'] = r_mean_v[is_mend]
    fct['fct_retfair'] = r_mean_r[is_mend]
    fct['fct_ysrt'] = (fct['fct_volfair'] + fct['fct_retfair']) / 2.0

    fct = fct.swaplevel(0, 1).sort_index()
    return fct[FCT_COLS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--start', default=dl.START)
    ap.add_argument('--end', default=dl.END)
    ap.add_argument('--limit-days', type=int, default=None, help='只跑前 N 个交易日(冒烟测试)')
    ap.add_argument('--domain', type=int, choices=[238, 240], default=238,
                    help='日内域: 238=09:32-14:59(剔首末两根, 研报字面, 默认); 240=09:31-15:00(敏感性)')
    ap.add_argument('--window', type=int, choices=[3, 4, 5], default=5,
                    help='耀眼/黯淡窗口长度: 5=事件分钟及其后 4 分钟(研报主口径, 默认)')
    ap.add_argument('--no-boxcox', action='store_true',
                    help='对照实验: 不做 Box-Cox, 直接对原始成交量差分取 mean±std')
    args = ap.parse_args()

    first, last = (1, 238) if args.domain == 238 else (1, 239)

    log('Step 1-2 分钟 → 日度因子 ...')
    daily, all_dates = build_daily_panel(args.start, args.end, args.limit_days,
                                         first, last, args.window, not args.no_boxcox)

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
    elif args.no_boxcox:
        out_path = os.path.join(BASE, 'fct_df.noboxcox.parquet')
        log(f'⚠️ 非默认口径(--no-boxcox): 不覆盖正式产物, 改写 {out_path}')
    elif args.domain != 238:
        out_path = os.path.join(BASE, f'fct_df.domain_{args.domain}.parquet')
        log(f'⚠️ 非默认口径(--domain {args.domain}): 不覆盖正式产物, 改写 {out_path}')
    elif args.window != 5:
        out_path = os.path.join(BASE, f'fct_df.window_{args.window}.parquet')
        log(f'⚠️ 非默认口径(--window {args.window}): 不覆盖正式产物, 改写 {out_path}')
    tmp = out_path + '.tmp'
    fct_full.to_parquet(tmp)
    os.replace(tmp, out_path)          # 原子替换: 中途崩溃不会留下半个 parquet
    log(f'已保存 {out_path}: {fct_full.shape}, 非 NaN 占比 {fct_full.notna().mean().mean():.4f}')

    last_d = fct.index.get_level_values('trade_date').max()
    print(f'\n=== 最后一个月底({pd.Timestamp(last_d).date()}) 因子截面统计 ===')
    print(fct.loc[last_d].describe().loc[['mean', 'std']].T.round(6).to_string())


if __name__ == '__main__':
    main()
