# -*- coding: utf-8 -*-


import importlib.util
import os
import sys

import numpy as np
import pandas as pd

# 绘图: Agg 后端, 把框架绘图函数里的 plt.show() 替换为"保存 PNG + 关闭"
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

# ---------------------------------------------------------------------------
# 路径适配 (脚本在 code/, 产物在 回测结果/, 回测框架在项目根目录)
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(_HERE)
_PROJ = os.path.dirname(os.path.dirname(BASE))      # 曹春晓量化因子复现/
OUT_DIR = os.path.join(BASE, '回测结果')
sys.path.insert(0, _HERE)
import data_loader as dl   # noqa: E402  唯一数据源: <项目根>/行情数据/daily/

# ---------------------------------------------------------------------------
# 动态导入回测框架 (项目根目录的 通用初步回测框架)
# ---------------------------------------------------------------------------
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

FCT_COLS = [
    'fct_interday_raw', 'fct_interday_volflip', 'fct_interday_turnflip', 'fct_interday_modified',
    'fct_intraday_raw', 'fct_intraday_volflip', 'fct_intraday_turnflip', 'fct_intraday_modified',
    'fct_overnight_raw', 'fct_overnight_volflip', 'fct_overnight_turnflip', 'fct_overnight_modified',
    'fct_team_coin',
]
PERIODS = (1,)              # 月频: 持有期 = 1 个月 (框架 period 参数, 在月频面板上即月数)
TRADE_DAYS_PER_MONTH = 21   # 年化用: 每月≈21 个交易日 (框架 252/总天数 的换算)
PLOT_DIR = os.path.join(OUT_DIR, 'plots/monthly')  # 月度图 → 回测结果/plots/monthly/
PLOT_FACTORS = FCT_COLS
os.makedirs(PLOT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# qcut 并列鲁棒化 (仅本脚本生效, 框架文件不改):
#   extreme_MAD 去极值会把大量股票钉在上下界 → 因子值大量并列 → 框架的
#   pd.qcut(duplicates='drop') 出现退化桶 (fct_overnight_volflip 的 Q10 仅 474 只)。
#   先 rank(method='first') 再等频切分, 保证严格 10 等分; IC/ICIR 用秩相关, 不受影响。
# ---------------------------------------------------------------------------
_orig_qcut = pd.qcut

def _qcut_robust(x, q, labels=False, duplicates='drop'):
    return _orig_qcut(x.rank(method='first'), q, labels=labels)

def _enable_robust_qcut():
    pd.qcut = _qcut_robust

def _disable_robust_qcut():
    pd.qcut = _orig_qcut

_enable_robust_qcut()

# 框架绘图里的持有期标签是"X天", 月频下应为"X月"——包装替换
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

# 把 plt.show() 替换为保存 PNG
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

# ---------------------------------------------------------------------------
# 读取与预处理 —— 与日频回测同一套, 但先重采样到"月底"
# ---------------------------------------------------------------------------
print('读取数据 ...')
# 面板只需要框架要的几列: close_adj 算收益, is_st/listed_days 做样本过滤
price_data = dl.load_price_panel(cols=['close_adj', 'is_st', 'listed_days'])
fct_df = pd.read_parquet(os.path.join(BASE, 'fct_df.parquet'))[FCT_COLS].sort_index()
price_data = pd.concat([price_data, fct_df], axis=1, join='inner')

# 每月最后一个交易日
_dates = price_data.index.get_level_values('trade_date').unique()
_ds = pd.Series(_dates, index=_dates)
month_end = _ds.groupby(_dates.to_period('M')).max()
is_mend = price_data.index.get_level_values('trade_date').isin(set(month_end))
price_m = price_data[is_mend].copy()
print(f'月底面板: {price_m.shape[0]} 行, {len(month_end)} 个月底交易日')

print('极值处理 + 标准化 + 预处理 (与日频回测一致, 作用于月底面板) ...')
price_m[FCT_COLS] = extreme_MAD(price_m[FCT_COLS])
price_m[FCT_COLS] = standardize_z(price_m[FCT_COLS].fillna(0))
price_m = preprocess_data(price_m)
print(f'预处理后样本: {price_m.shape}')

# 【时序修正】close_adj 整体下移一个月: 每行存上一月末收盘。
# 使框架 shift(-1)/shift(-2) 算出的持有期收益 = 次月收益 close[T+1]/close[T]-1 (研报口径)。
cw = price_m['close_adj'].unstack('ts_code').shift(1)
price_m['close_adj'] = cw.stack()
print('close_adj 已下移一个月 → 框架持有期收益 = 次月收益 (研报口径)')

# ---------------------------------------------------------------------------
# 逐因子回测 —— 完全复用框架函数, period=1 即月频
# ---------------------------------------------------------------------------
print('\n' + '=' * 100)
print('月度频率单因子回测汇总  (框架 factor_analysis, 月底因子→次月收益, 月度调仓)')
print('=' * 100)

rows = []
for col in FCT_COLS:
    factor_series = price_m[col]
    results = factor_analysis(factor_series, price_m, periods=PERIODS, quantiles=10)
    perform = analyze_factor_performance(results)
    direction = determine_factor_direction(perform)

    # 绘图: 三张图全部由框架产出(绩效面板 / 分层净值 / 多空净值)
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
        # Q1~Q10 月均收益
        qm = df.groupby(['trade_date', 'quantile'])[f'return_{p}d'].mean()
        qm_mean = qm.groupby('quantile').mean()
        # 目标组月度收益 → 组合指标 (年化按 21 交易日/月)
        rp = qm.reset_index().pivot(index='trade_date', columns='quantile', values=f'return_{p}d')
        tq = direction[p]['target_quantile']
        target_returns = rp[tq].dropna()
        ls_m = (rp[10] - rp[1]).dropna()            # 多空月度收益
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
pd.set_option('display.width', 200)
pd.set_option('display.max_columns', 30)

for col in FCT_COLS:
    sub = summary[summary['因子'] == col]
    print(sub[['持有期', '方向', 'RankIC', 'ICIR', 'Q1月均', 'Q10月均',
               '多空累计(Q10-Q1累计差)', '多空年化', '多空夏普', '月胜率']].to_string(
               index=False, float_format=lambda x: f'{x:.4f}'))

print('\n' + '=' * 100)
print('月频 Rank IC 对比 (全部 13 因子)')
print('=' * 100)
print(summary.set_index('因子')[['RankIC', 'ICIR']].to_string(float_format=lambda x: f'{x:.4f}'))

summary.to_csv(os.path.join(OUT_DIR, '月度回测结果汇总.csv'), index=False, encoding='utf-8-sig')
print('\n已保存', os.path.join(OUT_DIR, '月度回测结果汇总.csv'))
