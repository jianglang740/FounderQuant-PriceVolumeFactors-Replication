# -*- coding: utf-8 -*-
"""
因子看板数据导出
================
读取仓库内全部因子目录（fct_df.parquet + 回测结果 CSV + 文档），
用仓库唯一回测框架重放「月度调仓」回测，导出前端 ECharts 所需的序列：

  - IC 时间序列 / 累计 IC / 分年度 IC / IC 分布
  - 十分组累计净值 / 十分组月均收益
  - 多空组合累计净值
  - 汇总指标（直接取 月度回测结果汇总.csv）

输出：
  dashboard/data/manifest.json
  dashboard/data/fangzheng/<slug>.json
  dashboard/data/huatai/<slug>.json

运行（仓库根目录）：
  /opt/anaconda3/bin/python dashboard/build/export_data.py
"""
import importlib.util
import json
import os
import re
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
pd.set_option('display.max_columns', 50)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
DASH = os.path.join(ROOT, 'dashboard')
OUT = os.path.join(DASH, 'data')
FRAME_PATH = os.path.join(ROOT, '通用初步回测框架（两份面板数据）.py')


def log(msg):
    print(msg, flush=True)


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


frame = load_module(FRAME_PATH, 'fct_frame')

# 并列鲁棒化：与各 backtest_*_月度.py 完全一致的 qcut 替换
_orig_qcut = pd.qcut


def _qcut_robust(x, q, labels=False, duplicates='drop'):
    return _orig_qcut(x.rank(method='first'), q, labels=labels)


pd.qcut = _qcut_robust


# ---------------------------------------------------------------------------
# 因子分组定义（顺序 = 研报系列顺序）
# ---------------------------------------------------------------------------
FZ = '方正金工高频量价因子'
HT = '华泰证券大类因子'


def fz_group(slug, dirname, name, base_map, star_cols, order):
    return dict(cat='fangzheng', category=FZ, slug=slug, dirname=dirname,
                name=name, base_map=base_map, star=set(star_cols), order=order)


def ht_group(slug, dirname, name, labels, order):
    return dict(cat='huatai', category=HT, slug=slug, dirname=dirname,
                name=name, labels=labels, star=set(), order=order)


GROUPS = [
    fz_group('shidumaoxian', '适度冒险因子', '适度冒险',
             {'fct_vol_m': '耀眼波动率 月均', 'fct_vol_s': '耀眼波动率 月稳',
              'fct_vol': '耀眼波动率', 'fct_ret_m': '耀眼收益率 月均',
              'fct_ret_s': '耀眼收益率 月稳', 'fct_ret': '耀眼收益率', 'sdmx': '适度冒险'},
             {'fct_sdmx'}, 1),
    fz_group('wanzhengchaoxi', '完整潮汐因子', '完整潮汐',
             {'tide_full': '全潮汐', 'tide_strong': '强势半潮汐', 'tide_weak': '弱势半潮汐',
              'wqd': '完整潮汐'},
             {'fct_wqd'}, 2),
    fz_group('yongpanggaofeng', '勇攀高峰因子', '勇攀高峰',
             {'yp': '攀登', 'ypgf': '勇攀高峰'},
             {'fct_ypgf'}, 3),
    fz_group('qiuduiyingbi', '球队硬币因子', '球队硬币',
             {'interday_raw': '传统日间反转', 'interday_volflip': '日间反转-波动翻转',
              'interday_turnflip': '日间反转-换手翻转', 'interday_modified': '修正日间反转',
              'intraday_raw': '传统日内反转', 'intraday_volflip': '日内反转-波动翻转',
              'intraday_turnflip': '日内反转-换手翻转', 'intraday_modified': '修正日内反转',
              'overnight_raw': '隔夜距离', 'overnight_volflip': '隔夜反转-波动翻转',
              'overnight_turnflip': '隔夜反转-换手翻转', 'overnight_modified': '修正隔夜反转',
              'team_coin': '球队硬币'},
             {'fct_team_coin'}, 4),
    fz_group('yunkaiwusan', '云开雾散因子', '云开雾散',
             {'ambcorr': '模糊关联度', 'amtratio': '模糊金额比', 'volratio': '模糊数量比',
              'spread': '模糊价差', 'corrspread': '修正模糊价差', 'yun_kai_wu_san': '云开雾散'},
             {'fct_yun_kai_wu_san'}, 5),
    fz_group('feiepuhuo', '飞蛾扑火因子', '飞蛾扑火',
             {'jump': '跳跃度', 'amp_rev1': '修正振幅 1', 'amp_rev2': '修正振幅 2',
              'amp_rev': '修正振幅', 'fmph': '飞蛾扑火'},
             {'fct_fmph'}, 6),
    fz_group('shuizhongxingzhou', '水中行舟因子', '水中行舟',
             {'suibo': '随波逐流', 'm_guyan': '月均孤雁', 's_guyan': '月稳孤雁',
              'guyan': '孤雁出群', 'sxzh': '水中行舟'},
             {'fct_sxzh'}, 7),
    fz_group('huayinlinjian', '花隐林间因子', '花隐林间',
             {'chao': '朝没晨雾', 'wu': '午蔽古木', 'ye': '夜眠霜路', 'huayin': '花隐林间'},
             {'fct_huayin'}, 8),
    fz_group('daizhueryijiu', '待著而救因子', '待著而救',
             {'fct_dzej': '待著而救', 'dzej': '跟随系数'},
             {'fct_dzej'}, 9),
    fz_group('duokongboyi', '多空博弈因子', '多空博弈',
             {'bsr': '成交量博弈-收益率', 'bsp': '成交量博弈-日内相对位置', 'vbs': '成交量博弈',
              'amp': '振幅博弈', 'ab': '振幅博弈', 'dkby': '多空博弈'},
             {'fct_dkby'}, 10),
    fz_group('xietongxiaoying', '协同效应因子', '协同效应',
             {'vs': '成交量协同', 'ps': '协同价差', 'xty': '协同效应'},
             {'fct_xty'}, 11),
    fz_group('yishitongren', '一视同仁因子', '一视同仁',
             {'volfair': '波动公平度', 'retfair': '收益公平度', 'ysrt': '一视同仁'},
             {'fct_ysrt'}, 12),
    fz_group('jiliuyongjin', '激流勇进因子', '激流勇进',
             {'jjxj': '激流勇进'}, {'fct_jjxj'}, 13),
    fz_group('anliuyongdong', '暗流涌动因子', '暗流涌动',
             {'ent': '成交量熵值', 'elas': '流动性弹性', 'anliu': '暗流涌动'},
             {'fct_anliu'}, 14),
    fz_group('dishuichuanshi', '滴水穿石因子', '滴水穿石',
             {'dscs': '滴水穿石'}, {'fct_dscs'}, 15),
]

# ---- 华泰：逐列生成标签 ----
_ht_labels = {
    'valuation': {'fct_ep': 'EP（盈利收益率）', 'fct_bp': 'BP（账面市值比）',
                  'fct_sp': 'SP（营收市值比）', 'fct_dp': 'DP（股息率）'},
    'technical': {f'fct_alpha{n}': f'Alpha{n}' for n in (3, 13, 15, 16, 44, 50, 55)},
}
_m = {}
for n in (1, 3, 6, 12):
    _m[f'fct_return_{n}m'] = f'收益率 {n}M'
    _m[f'fct_wgt_return_{n}m'] = f'换手加权收益 {n}M'
    _m[f'fct_exp_wgt_return_{n}m'] = f'指数衰减加权收益 {n}M'
_m['fct_halpha'] = 'HAlpha（60M 回归截距，proxy）'
_ht_labels['momentum'] = _m

_t = {}
for n in (1, 3, 6):
    _t[f'fct_turn_{n}m'] = f'日均换手 {n}M'
    _t[f'fct_bias_turn_{n}m'] = f'换手乖离 {n}M'
    _t[f'fct_std_turn_{n}m'] = f'换手标准差 {n}M'
    _t[f'fct_bias_std_turn_{n}m'] = f'换手标准差乖离 {n}M'
_ht_labels['turnover'] = _t

_v = {}
for n in (1, 3, 4, 5, 6):
    _v[f'fct_std_{n}m'] = f'收益波动 {n}M'
for n in (4,):
    _v[f'fct_high_r_std_{n}m'] = f'日内最大涨幅波动 {n}M'
    _v[f'fct_low_r_std_{n}m'] = f'日内最大跌幅波动 {n}M'
for n in (5,):
    _v[f'fct_hml_r_std_{n}m'] = f'高低波动差 {n}M'
    _v[f'fct_hpl_r_std_{n}m'] = f'高低波动和 {n}M'
_v['fct_id1_std_3m'] = 'id1 残差波动 3M（proxy）'
for k, lab in (('std', '残差波动'), ('std_up', '残差上行波动'), ('std_down', '残差下行波动'),
               ('std_umd', '残差上行-下行'), ('std_upd', '残差上行+下行')):
    _v[f'fct_id2_{k}_3m'] = f'id2 {lab} 3M（proxy）'
_ht_labels['volatility'] = _v

_h = {}
for f, fn in (('ep', 'EP'), ('bp', 'BP'), ('sp', 'SP'), ('dp', 'DP')):
    for q in (2, 4, 8, 12):
        _h[f'fct_ts_rank_{f}_{q}q'] = f'时序分位 {fn} · {q}季'
_ht_labels['hist_quantile'] = _h

GROUPS += [
    ht_group('valuation', '估值因子', '估值', _ht_labels['valuation'], 1),
    ht_group('momentum', '动量因子', '动量', _ht_labels['momentum'], 2),
    ht_group('turnover', '换手率因子', '换手率', _ht_labels['turnover'], 3),
    ht_group('volatility', '波动率因子', '波动率', _ht_labels['volatility'], 4),
    ht_group('technical', '技术因子', '技术', _ht_labels['technical'], 5),
    ht_group('hist_quantile', '历史分位数因子', '历史分位数', _ht_labels['hist_quantile'], 6),
]


# ---------------------------------------------------------------------------
# 每个因子的一段「因子逻辑」简介（展示在看板「复现结论」上方）
# ---------------------------------------------------------------------------
LOGIC = {
    # ---------------- 方正金工 ----------------
    'shidumaoxian':
        '研报从日内成交量激增时刻切入：放量往往伴随信息冲击，若激增时刻的价格波动与收益都显著偏离当日截面常态，'
        '说明交易拥挤或反应过度。因子把「耀眼波动率」与「耀眼收益率」同截面均值的距离按月聚合，偏离越远，未来收益越差，方向为负。',
    'wanzhengchaoxi':
        '个股成交量在日内呈潮汐式起落。研报先用 9 分钟邻域成交量定位「顶峰、涨潮、退潮」时刻，再用这些时刻之间的价格变化速率'
        '刻画一段完整潮汐及强势/弱势半潮汐。潮汐越强，说明日内交易对价格的推动越剧烈，未来收益越低。',
    'yongpanggaofeng':
        '研报关注异常高波动分钟里「价格波动」与「收益/波动比」的协方差：若高波动同时伴随高收益效率，说明资金在主动推升。'
        '月内对该协方差取均值与标准差并按研报结构合成，值越大越偏正向。',
    'qiuduiyingbi':
        '把个股日间、日内、隔夜的动量/反转分别与截面比较，再用波动与换手做「硬币式」翻转修正：同样的价格变化，'
        '在高波动或高换手环境下更可能是噪声，应反向理解。三个维度修正后等权合成为球队硬币，整体呈反转（负向）。',
    'yunkaiwusan':
        '研报用「波动率的波动率」度量投资者面对的模糊性，并考察模糊性与成交额、成交量、价差的日内关联。'
        '模糊关联度、金额比、数量比、价差等维度越偏离市场常态，定价越不充分，未来收益越低。',
    'feiepuhuo':
        '用分钟收益的单利与连续复利之差构造「跳跃度」，捕捉价格跳跃中的非线性残差；再用跳跃度对传统振幅做方向修正'
        '（太阳型/火把型）。跳跃与修正振幅越极端，未来收益越差。',
    'shuizhongxingzhou':
        '研报把成交额拆成「随波逐流」与「孤雁出群」两面：前者看个股成交额是否跟随市场节奏，后者看个股与同类股票的背离。'
        '两者方向相反，按研报结构合成后，成交额越背离市场，未来收益越低。',
    'huayinlinjian':
        '用分钟收益对成交量变化及其滞后项做带截距回归，把价格变化分解为「市场/基本面推动」与「突发信息噪声」。'
        '朝没晨雾、午蔽古木、夜眠霜路分别刻画噪声、截距强弱与隔夜信息，三列 z 后合成，噪声越强未来收益越低。',
    'daizhueryijiu':
        '个股出现海量成交后，后续几分钟的成交量是否跟随，反映大单之后的接力意愿。研报取当日成交量最大的若干分钟为'
        '「优势时刻」，计算其后 5 分钟量能相对该分钟的跟随系数；跟随越强，未来收益越低。',
    'duokongboyi':
        '研报把日内每分钟的成交量/振幅按「过去 5 分钟收益」或「日内相对位置」排序，用正序与倒序累积和之差度量多空博弈的'
        '激烈程度，再做截面距离化。博弈越激烈，未来收益越低。',
    'xietongxiaoying':
        '从「协同」角度衡量股票性价比：一边看个股成交量与同状态股票的协同程度，一边看个股相对最协同股票群的收益差'
        '（协同价差）。协同越强、价差越不利，未来收益越低；本复现中成交量协同子因子符号与研报相反。',
    'yishitongren':
        '研报比较成交量激增与骤降时刻的对称性：若激增与骤降时刻的波动、收益差异很大，说明市场对两类冲击「不一视同仁」。'
        '波动公平度与收益公平度按日内收益加权后月度聚合，越极端未来收益越低。',
    'jiliuyongjin':
        '在放量期间刻画买入强度：把分钟按放量/缩量与上涨/下跌分成四状态，比较各状态内成交额占比与成交量占比之差。'
        '放量下跌状态下的买入强度越大，说明逆势承接越强，未来收益越高（正向）。',
    'anliuyongdong':
        '从两个角度刻画日内成交量的「暗流」：一是成交量熵值，衡量个股交易节奏是跟随市场还是集中在少数时段；'
        '二是流动性弹性，衡量放量时刻的价格敏感度。两者都取「离截面均值的距离」，偏离常态越远，未来收益越低。',
    'dishuichuanshi':
        '研报对日内分钟成交量做去均值、Hann 窗与 FFT，考察 2–5 分钟周期频带的功率占比，刻画成交量的周期性节奏。'
        '节奏越强，说明交易行为越有规律，未来收益越高（正向）。',
    # ---------------- 华泰 ----------------
    'valuation':
        '用日线估值字段构造 EP、BP、SP、DP：盈利、净资产、营收、股息相对市值的比率。估值越便宜（比率越高），'
        '未来预期收益越高，四个因子方向均为正。',
    'momentum':
        '从过去 1/3/6/12 个月的原始收益、换手加权收益与指数衰减加权收益刻画动量，并用 60 个月市场回归截距构造 HAlpha。'
        'A 股样本上整体呈反转，短期与换手加权版本尤其明显。',
    'turnover':
        '换手率水平、相对 24 个月均值的乖离、以及换手率的波动，反映交易拥挤与分歧。换手越低、越稳定，'
        '未来收益通常越好，整体为负向。',
    'volatility':
        '用日收益标准差、日内最大涨幅/跌幅的波动、以及剔除市场/规模/BP 后的残差波动度量风险。低波动股票长期有溢价，'
        '因子整体为负向；id1/id2 使用代理的市场与风格收益。',
    'technical':
        '复现研报筛选出的 7 个量价 Alpha：对开盘价、最高价、收盘价、成交量、VWAP 做截面排序后，构造相关、协方差、'
        '时序极值等组合。方向不预设，由 IC 判断。',
    'hist_quantile':
        '把 EP、BP、SP、DP 放到个股自身过去 2/4/8/12 个季度的历史中取分位数，衡量当前估值相对自身历史的极端程度。'
        '分位越高，未来收益越高（估值类正向）。',
}


def label_for(group, col):
    """列名 -> 中文标签。"""
    if 'labels' in group:
        return group['labels'].get(col, col[4:] if col.startswith('fct_') else col)
    bm = group['base_map']
    if col in bm:
        return bm[col]
    body = col[4:] if col.startswith('fct_') else col
    if body.endswith('_mean'):
        b = body[:-5]
        return bm.get(b, b) + ' 月均'
    if body.endswith('_std'):
        b = body[:-4]
        return bm.get(b, b) + ' 月稳'
    return bm.get(body, body)


def parse_doc(dirc):
    """从因子文档提取研报标题与一句话结论（支持多行 blockquote）。"""
    docdir = os.path.join(dirc, '文档')
    report, summary = '', ''
    pdfs = sorted(f for f in os.listdir(docdir) if f.lower().endswith('.pdf')) if os.path.isdir(docdir) else []
    if pdfs:
        report = os.path.splitext(pdfs[0])[0]
    mds = sorted(f for f in os.listdir(docdir) if f.endswith('.md')) if os.path.isdir(docdir) else []
    if mds:
        text = open(os.path.join(docdir, mds[0]), encoding='utf-8').read()

        def field(label):
            out, active = [], False
            for ln in text.splitlines():
                if re.match(r'>\s*\*\*' + re.escape(label) + r'\*\*\s*[：:]', ln):
                    active = True
                    out.append(re.sub(r'^.*?\*\*' + re.escape(label) + r'\*\*\s*[：:]', '', ln).strip())
                    continue
                if active:
                    if re.match(r'>\s*\*\*[^*]+\*\*\s*[：:]', ln) or not ln.strip().startswith('>'):
                        break
                    out.append(re.sub(r'^\s*>\s?', '', ln).strip())
            return ' '.join(x for x in out if x)

        r = field('复现对象')
        s = field('一句话结论')
        if r:
            report = r
        if s:
            summary = s
        else:
            m = re.search(r'##\s*摘要\s*\n+(.+?)(?:\n\n)', text, re.S)
            if m:
                summary = re.sub(r'\s+', ' ', m.group(1)).strip()[:420]
    return report, summary


def r6(x):
    try:
        v = float(x)
        return None if not np.isfinite(v) else round(v, 6)
    except Exception:
        return None


def fmt_dates(idx):
    return [str(pd.Timestamp(d).date()) for d in idx]


def export_group(group):
    if group['cat'] == 'fangzheng':
        dirc = os.path.join(ROOT, '方正金工高频量价因子复现', '因子资产', group['dirname'])
    else:
        dirc = os.path.join(ROOT, '华泰证券大类因子复现', '因子资产', group['dirname'])

    log('\n>>> %s / %s' % (group['category'], group['name']))
    dl = load_module(os.path.join(dirc, 'code', 'data_loader.py'), 'dl_' + group['slug'])
    try:
        price = dl.load_price_panel(cols=['close_adj', 'is_st', 'listed_days'], verbose=False)
    except TypeError:
        price = dl.load_price_panel(cols=['close_adj', 'is_st', 'listed_days'])

    fct = pd.read_parquet(os.path.join(dirc, 'fct_df.parquet')).sort_index()
    cols = list(fct.columns)
    price = pd.concat([price, fct[cols]], axis=1, join='inner')
    log('  面板: %s, 列数 %d' % (price.shape, len(cols)))

    dates = price.index.get_level_values('trade_date').unique()
    ds = pd.Series(dates, index=dates)
    month_end = ds.groupby(dates.to_period('M')).max()
    is_mend = price.index.get_level_values('trade_date').isin(set(month_end))
    pm = price[is_mend].copy()

    pm[cols] = frame.extreme_MAD(pm[cols])
    pm[cols] = frame.standardize_z(pm[cols].fillna(0))
    pm = frame.preprocess_data(pm)
    pm['close_adj'] = pm['close_adj'].unstack('ts_code').shift(1).stack()
    log('  月底面板: %s, 月末交易日 %d' % (pm.shape, len(month_end)))

    csv_path = os.path.join(dirc, '回测结果', '月度回测结果汇总.csv')
    csv = pd.read_csv(csv_path, encoding='utf-8-sig').set_index('因子')
    if csv.index.has_duplicates:
        csv = csv[~csv.index.duplicated(keep='first')]

    report, summary = parse_doc(dirc)
    columns_out = []
    for col in cols:
        if col not in pm.columns:
            continue
        try:
            res = frame.factor_analysis(pm[col], pm, periods=(1,), quantiles=10)
            perf = frame.analyze_factor_performance(res)
            if 1 not in perf:
                log('    [skip] %s: 无有效结果' % col)
                continue
            pf = perf[1]
            df = pf['data']
            ic = pf['ic_series'].dropna()
            qm = df.groupby(['trade_date', 'quantile'])['return_1d'].mean()
            rp = qm.reset_index().pivot(index='trade_date', columns='quantile', values='return_1d')
            cum = (1 + rp).cumprod()
            ls = (rp[10] - rp[1]).dropna() if (1 in rp.columns and 10 in rp.columns) else pd.Series(dtype=float)
            ls_nv = (1 + ls).cumprod()
            qmean = qm.groupby('quantile').mean()

            hist, edges = np.histogram(ic.values, bins=20) if len(ic) else (np.array([]), np.array([]))
            annual = ic.groupby(ic.index.year).mean() if len(ic) else pd.Series(dtype=float)

            row = csv.loc[col] if col in csv.index else None
            metrics = {}
            if row is not None:
                metrics = {
                    'direction': str(row.get('方向', '')),
                    'targetGroup': str(row.get('目标组', '')),
                    'rankIC': r6(row.get('RankIC')),
                    'icir': r6(row.get('ICIR')),
                    'q1Mean': r6(row.get('Q1月均')),
                    'q10Mean': r6(row.get('Q10月均')),
                    'lsCum': r6(row.get('多空累计(Q10-Q1累计差)')),
                    'lsAnnual': r6(row.get('多空年化')),
                    'lsSharpe': r6(row.get('多空夏普')),
                    'winRate': r6(row.get('月胜率')),
                    'targetCum': r6(row.get('目标组累计')),
                    'targetAnnual': r6(row.get('目标组年化')),
                    'targetSharpe': r6(row.get('目标组夏普')),
                    'targetMaxDD': r6(row.get('目标组最大回撤')),
                }
            metrics['icPosRatio'] = r6((ic > 0).mean()) if len(ic) else None
            metrics['months'] = int(len(ic))

            columns_out.append({
                'column': col,
                'label': label_for(group, col),
                'star': col in group['star'],
                'metrics': metrics,
                'coverage': {
                    'dailyNonNan': r6(fct[col].notna().mean()),
                    'firstMonth': str(ic.index.min().date()) if len(ic) else None,
                    'lastMonth': str(ic.index.max().date()) if len(ic) else None,
                },
                'series': {
                    'ic': {'dates': fmt_dates(ic.index), 'values': [r6(v) for v in ic.values]},
                    'icCum': {'dates': fmt_dates(ic.index),
                              'values': [r6(v) for v in np.cumsum(ic.values)]},
                    'quantileNet': {
                        'dates': fmt_dates(cum.index),
                        **{'Q%d' % int(q): [r6(v) for v in cum[q].values] for q in cum.columns}
                    },
                    'longShortNet': {'dates': fmt_dates(ls_nv.index),
                                     'values': [r6(v) for v in ls_nv.values]},
                    'quantileMean': {'Q%d' % int(q): r6(qmean.get(q)) for q in qmean.index},
                    'annualIC': [{'year': int(y), 'ic': r6(v)} for y, v in annual.items()],
                    'icHist': {'edges': [r6(v) for v in edges], 'counts': [int(v) for v in hist]},
                },
            })
            log('    ok %-28s IC=%s' % (col, metrics.get('rankIC')))
        except Exception as e:
            log('    [ERR] %s: %r' % (col, e))

    payload = {
        'category': group['category'],
        'cat': group['cat'],
        'slug': group['slug'],
        'factor': group['name'],
        'dirname': group['dirname'],
        'order': group['order'],
        'report': report,
        'summary': summary,
        'logic': LOGIC.get(group['slug'], ''),
        'columns': columns_out,
    }
    os.makedirs(os.path.join(OUT, group['cat']), exist_ok=True)
    path = os.path.join(OUT, group['cat'], group['slug'] + '.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, separators=(',', ':'))
    log('  写出 %s (%d 列)' % (os.path.relpath(path, ROOT), len(columns_out)))
    return payload


def main():
    os.makedirs(OUT, exist_ok=True)
    groups_meta = {'fangzheng': [], 'huatai': []}
    for g in GROUPS:
        try:
            payload = export_group(g)
        except Exception as e:
            log('!!! 目录 %s 失败: %r' % (g['dirname'], e))
            continue
        groups_meta[g['cat']].append({
            'key': g['slug'],
            'name': g['name'],
            'report': payload['report'],
            'summary': payload['summary'],
            'logic': payload.get('logic', ''),
            'file': 'data/%s/%s.json' % (g['cat'], g['slug']),
            'items': [{'column': c['column'], 'label': c['label'], 'star': c['star']}
                      for c in payload['columns']],
        })

    manifest = {
        'generatedAt': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M'),
        'categories': [
            {'key': 'fangzheng', 'name': FZ, 'groups': groups_meta['fangzheng']},
            {'key': 'huatai', 'name': HT, 'groups': groups_meta['huatai']},
        ],
    }
    path = os.path.join(OUT, 'manifest.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    log('\n完成：%s' % os.path.relpath(path, ROOT))


if __name__ == '__main__':
    main()
