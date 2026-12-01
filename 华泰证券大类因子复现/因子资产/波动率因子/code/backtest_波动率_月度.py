# -*- coding: utf-8 -*-
"""
华泰「波动率大类」——月度回测
==========================
沿用仓库根目录《通用初步回测框架（两份面板数据）.py》，口径与方正子项目一致：
  1. 日频面板重采样到每月最后一个交易日；
  2. factor_analysis(periods=(1,))；
  3. close_adj 整体下移一个月，使持有期收益 = 次月收益；
  4. calculate_portfolio_metrics(period_days=21) 做月频年化；
  5. 调用框架期间把 pd.qcut 换成 rank(method='first') 等频切分，避免退化桶；
  6. 三张标准图全部由框架绘制。

运行：python backtest_波动率_月度.py
输出：../回测结果/月度回测结果汇总.csv + ../回测结果/plots/monthly/（15 列 × 3 图）
"""

import importlib.util
import os
import sys

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

_cjk = ['PingFang SC', 'Hiragino Sans GB', 'Heiti SC', 'Songti SC', 'STHeiti',
        'Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'WenQuanYi Micro Hei']
_avail = {f.name for f in font_manager.fontManager.ttflist}
_font = next((c for c in _cjk if c in _avail), None)
if _font:
    plt.rcParams['font.sans-serif'] = [_font] + plt.rcParams['font.sans-serif']
plt.rcParams['axes.unicode_minus'] = False

_HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(_HERE)
OUT_DIR = os.path.join(BASE, '回测结果')
sys.path.insert(0, _HERE)
import data_loader as dl   # noqa: E402
_PROJ = dl.BASE           # 仓库根目录（回测框架所在处）

FRAME_PATH = os.path.join(_PROJ, '通用初步回测框架（两份面板数据）.py')
spec = importlib.util.spec_from_file_location('fct_frame', FRAME_PATH)
frame = importlib.util.module_from_spec(spec)
spec.loader.exec_module(frame)

extreme_MAD = frame.extreme_MAD
standardize_z = frame.standardize_z
preprocess_data = frame.preprocess_data
factor_analysis = frame.factor_analysis
analyze_factor_performance = frame.analyze_factor_performance
determine_factor_direction = frame.determine_factor_direction
calculate_portfolio_metrics = frame.calculate_portfolio_metrics
plot_factor_performance = frame.plot_factor_performance
plot_quantile_returns_separate = frame.plot_quantile_returns_separate
plot_long_short_netvalue = frame.plot_long_short_netvalue

FCT_COLS = ['fct_std_1m', 'fct_std_3m', 'fct_std_4m', 'fct_std_5m', 'fct_std_6m',
            'fct_high_r_std_4m', 'fct_low_r_std_4m', 'fct_hml_r_std_5m', 'fct_hpl_r_std_5m',
            'fct_id1_std_3m', 'fct_id2_std_3m',
            'fct_id2_std_up_3m', 'fct_id2_std_down_3m', 'fct_id2_std_umd_3m', 'fct_id2_std_upd_3m']
PERIODS = (1,)
TRADE_DAYS_PER_MONTH = 21
PLOT_DIR = os.path.join(OUT_DIR, 'plots/monthly')
PLOT_FACTORS = FCT_COLS
os.makedirs(PLOT_DIR, exist_ok=True)

_orig_qcut = pd.qcut


def _qcut_robust(x, q, labels=False, duplicates='drop'):
    return _orig_qcut(x.rank(method='first'), q, labels=labels)


def _enable_robust_qcut():
    pd.qcut = _qcut_robust


def _disable_robust_qcut():
    pd.qcut = _orig_qcut


_enable_robust_qcut()

_orig_title, _orig_st, _orig_xt = plt.title, plt.Axes.set_title, plt.Axes.set_xticklabels


def _repl(x):
    if isinstance(x, str):
        return x.replace('天', '月')
    if isinstance(x, list):
        return [_repl(i) for i in x]
    return x


def _patch_label(*a, _fn, _self=None, **k):
    if a:
        a = (_repl(a[0]),) + a[1:]
    if 'label' in k:
        k['label'] = _repl(k['label'])
    return _fn(_self, *a, **k) if _self is not None else _fn(*a, **k)


def _patch():
    plt.title = lambda *a, **k: _patch_label(*a, _fn=_orig_title, **k)
    plt.Axes.set_title = lambda self, *a, **k: _patch_label(*a, _self=self, _fn=_orig_st, **k)
    plt.Axes.set_xticklabels = lambda self, labels, *a, **k: _orig_xt(self, _repl(labels), *a, **k)


def _restore():
    plt.title, plt.Axes.set_title, plt.Axes.set_xticklabels = _orig_title, _orig_st, _orig_xt


_plot_names = []


def _show_save():
    if _plot_names:
        fname = os.path.join(PLOT_DIR, _plot_names.pop(0))
    else:
        fname = os.path.join(PLOT_DIR, f'figure_{len(os.listdir(PLOT_DIR)):03d}.png')
    fig = plt.gcf()
    fig.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  已保存图表: {fname}')


plt.show = _show_save

print('读取数据 ...')
price_data = dl.load_price_panel(cols=['close_adj', 'is_st', 'listed_days'])
fct_df = pd.read_parquet(os.path.join(BASE, 'fct_df.parquet'))[FCT_COLS].sort_index()
price_data = pd.concat([price_data, fct_df], axis=1, join='inner')

_dates = price_data.index.get_level_values('trade_date').unique()
_ds = pd.Series(_dates, index=_dates)
month_end = _ds.groupby(_dates.to_period('M')).max()
is_mend = price_data.index.get_level_values('trade_date').isin(set(month_end))
price_m = price_data[is_mend].copy()
print(f'月底面板: {price_m.shape[0]} 行, {len(month_end)} 个月底交易日')

print('极值处理 + 标准化 + 预处理 (作用于月底面板) ...')
price_m[FCT_COLS] = extreme_MAD(price_m[FCT_COLS])
price_m[FCT_COLS] = standardize_z(price_m[FCT_COLS].fillna(0))
price_m = preprocess_data(price_m)
print(f'预处理后样本: {price_m.shape}')

# close_adj 整体下移一个月：每行存上一月末收盘，框架 shift(-1) 即次月收益。
cw = price_m['close_adj'].unstack('ts_code').shift(1)
price_m['close_adj'] = cw.stack()
print('close_adj 已下移一个月 → 框架持有期收益 = 次月收益')

print('\n' + '=' * 100)
print('估值大类月度回测汇总  (月底因子 → 次月收益, 10 分组等权)')
print('=' * 100)

rows = []
for col in FCT_COLS:
    factor_series = price_m[col]
    results = factor_analysis(factor_series, price_m, periods=PERIODS, quantiles=10)
    perform = analyze_factor_performance(results)
    direction = determine_factor_direction(perform)

    if col in PLOT_FACTORS:
        _plot_names[:] = [f'{col}_monthly_performance.png',
                          f'{col}_monthly_quantile_1m.png',
                          f'{col}_monthly_ls_netvalue.png']
        _patch()
        plot_factor_performance(perform)
        plot_quantile_returns_separate(perform)
        plot_long_short_netvalue(perform)
        _restore()

    for p in PERIODS:
        if p not in perform:
            continue
        pf = perform[p]
        df = pf['data']
        qm = df.groupby(['trade_date', 'quantile'])[f'return_{p}d'].mean()
        qm_mean = qm.groupby('quantile').mean()
        rp = qm.reset_index().pivot(index='trade_date', columns='quantile', values=f'return_{p}d')
        tq = direction[p]['target_quantile']
        target_returns = rp[tq].dropna()
        ls_m = (rp[10] - rp[1]).dropna()
        met = calculate_portfolio_metrics(target_returns, TRADE_DAYS_PER_MONTH)
        met_ls = calculate_portfolio_metrics(ls_m, TRADE_DAYS_PER_MONTH)
        win = (np.sign(ls_m) == np.sign(ls_m.mean())).mean()

        rows.append({
            '因子': col,
            '持有期': f'{p}月',
            '方向': direction[p]['direction'],
            '目标组': direction[p]['target_group'],
            'RankIC': pf['ic'],
            'ICIR': pf['ic_ir'],
            'Q1月均': qm_mean.get(1, np.nan),
            'Q10月均': qm_mean.get(10, np.nan),
            '多空累计(Q10-Q1累计差)': pf['long_short_return'],
            '多空年化': met_ls['年化收益率'],
            '多空夏普': met_ls['夏普比率'],
            '月胜率': win,
            '目标组累计': met['累计收益率'],
            '目标组年化': met['年化收益率'],
            '目标组夏普': met['夏普比率'],
            '目标组最大回撤': met['最大回撤'],
        })

summary = pd.DataFrame(rows)
pd.set_option('display.width', 220)
pd.set_option('display.max_columns', 30)

print(summary[['因子', '方向', '目标组', 'RankIC', 'ICIR', 'Q1月均', 'Q10月均',
               '多空累计(Q10-Q1累计差)', '多空年化', '多空夏普', '月胜率']].to_string(
    index=False, float_format=lambda x: f'{x:.4f}'))

summary.to_csv(os.path.join(OUT_DIR, '月度回测结果汇总.csv'), index=False, encoding='utf-8-sig')
print('\n已保存', os.path.join(OUT_DIR, '月度回测结果汇总.csv'))
