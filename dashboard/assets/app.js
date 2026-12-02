/* ============================================================
   因子看板 · 前端逻辑
   - 左树：两大类别 → 因子 → 全部子因子（含过程因子）
   - 右详情：指标卡 + ECharts 交互图表
   - 纯静态：数据来自 data/manifest.json 与 data/<cat>/<slug>.json
   ============================================================ */
(() => {
  'use strict';

  const contentEl = document.getElementById('content');
  const navEl = document.getElementById('nav');
  const searchEl = document.getElementById('search');
  const sidebarEl = document.getElementById('sidebar');
  const scrimEl = document.getElementById('scrim');
  const menuBtn = document.getElementById('menuBtn');

  const ANIM = !new URLSearchParams(location.search).has('noanim');

  const state = {
    manifest: null,
    cache: new Map(),
    charts: [],
    current: null,       // {cat, slug, column}
    collapsedCats: new Set(),
    openGroups: new Set(),
    seq: 0,
  };

  /* ---------------- 基础工具 ---------------- */
  const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (m) => (
    { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[m]
  ));
  const isNum = (v) => v !== null && v !== undefined && Number.isFinite(Number(v));
  const pct = (v) => (isNum(v) ? (Number(v) * 100).toFixed(2) + '%' : '—');
  const pct1 = (v) => (isNum(v) ? (Number(v) * 100).toFixed(1) + '%' : '—');
  const num2 = (v) => (isNum(v) ? Number(v).toFixed(2) : '—');
  const nv3 = (v) => (isNum(v) ? Number(v).toFixed(3) : '—');
  const md = (s) => String(s ?? '').replace(/\*\*/g, '');
  const month = (s) => String(s ?? '').slice(0, 7);

  const debounce = (fn, ms) => {
    let t;
    return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); };
  };

  function qColor(q) {
    const t = (q - 1) / 9;
    const a = [31, 78, 216], b = [192, 57, 43];
    const c = a.map((v, i) => Math.round(v + (b[i] - v) * t));
    return `rgb(${c.join(',')})`;
  }

  /* ---------------- 数据加载 ---------------- */
  async function loadManifest() {
    const r = await fetch('data/manifest.json', { cache: 'no-cache' });
    if (!r.ok) throw new Error(`manifest 读取失败 (${r.status})`);
    state.manifest = await r.json();
  }

  async function loadGroup(group) {
    if (state.cache.has(group.file)) return state.cache.get(group.file);
    const r = await fetch(group.file, { cache: 'no-cache' });
    if (!r.ok) throw new Error(`${group.file} 读取失败 (${r.status})`);
    const data = await r.json();
    state.cache.set(group.file, data);
    return data;
  }

  function findGroup(catKey, slug) {
    const cat = state.manifest?.categories.find((c) => c.key === catKey);
    const group = cat?.groups.find((g) => g.key === slug);
    return { cat, group };
  }

  /* ---------------- 侧栏渲染 ---------------- */
  function renderNav() {
    const cats = state.manifest.categories;
    navEl.innerHTML = cats.map((cat) => {
      const collapsed = state.collapsedCats.has(cat.key);
      const total = cat.groups.reduce((n, g) => n + g.items.length, 0);
      const groups = cat.groups.map((g) => {
        const open = state.openGroups.has(`${cat.key}/${g.key}`);
        const ordered = [...g.items].sort((a, b) => (b.star ? 1 : 0) - (a.star ? 1 : 0));
        const items = ordered.map((it) => `
          <button class="item" data-cat="${esc(cat.key)}" data-slug="${esc(g.key)}" data-col="${esc(it.column)}"
                  title="${esc(it.column)}">
            ${it.star ? '<span class="star">★</span>' : ''}
            <span class="i-label">${esc(it.label)}</span>
            <span class="i-col">${esc(it.column)}</span>
          </button>`).join('');
        return `
          <div class="group ${open ? 'open' : ''}" data-group="${esc(cat.key)}/${esc(g.key)}">
            <button class="group-head">
              <span class="g-chev">▶</span>
              <span class="g-name">${esc(g.name)}</span>
              <span class="g-count">${g.items.length}</span>
            </button>
            <div class="group-items">${items}</div>
          </div>`;
      }).join('');
      return `
        <section class="cat ${collapsed ? 'collapsed' : ''}" data-cat="${esc(cat.key)}">
          <button class="cat-head">
            <span class="dot"></span>
            <span>${esc(cat.name)}</span>
            <span class="count">${total}</span>
            <span class="chev">▾</span>
          </button>
          <div class="cat-body">${groups}</div>
        </section>`;
    }).join('');
    bindNav();
    if (state.current) markActive();
  }

  function bindNav() {
    navEl.querySelectorAll('.cat-head').forEach((btn) => {
      btn.addEventListener('click', () => {
        const cat = btn.closest('.cat');
        const key = cat.dataset.cat;
        cat.classList.toggle('collapsed');
        if (cat.classList.contains('collapsed')) state.collapsedCats.add(key);
        else state.collapsedCats.delete(key);
      });
    });
    navEl.querySelectorAll('.group-head').forEach((btn) => {
      btn.addEventListener('click', () => {
        const group = btn.closest('.group');
        group.classList.toggle('open');
        const key = group.dataset.group;
        if (group.classList.contains('open')) state.openGroups.add(key);
        else state.openGroups.delete(key);
      });
    });
    navEl.querySelectorAll('.item').forEach((btn) => {
      btn.addEventListener('click', () => {
        const { cat, slug, col } = btn.dataset;
        location.hash = `#/${cat}/${slug}/${col}`;
        closeSidebar();
      });
    });
  }

  function markActive() {
    const cur = state.current;
    navEl.querySelectorAll('.item').forEach((el) => {
      const on = el.dataset.cat === cur.cat && el.dataset.slug === cur.slug && el.dataset.col === cur.column;
      el.classList.toggle('active', on);
    });
  }

  function expandGroup(catKey, slug) {
    const key = `${catKey}/${slug}`;
    state.openGroups.add(key);
    state.collapsedCats.delete(catKey);
    const g = Array.from(navEl.querySelectorAll('.group')).find((el) => el.dataset.group === key);
    if (g) {
      g.classList.add('open');
      const cat = g.closest('.cat');
      if (cat) cat.classList.remove('collapsed');
      const item = g.querySelector('.item.active');
      if (item) item.scrollIntoView({ block: 'nearest' });
    }
  }

  /* ---------------- 搜索 ---------------- */
  const applySearch = debounce(() => {
    const q = searchEl.value.trim().toLowerCase();
    navEl.querySelectorAll('.group').forEach((groupEl) => {
      const catKey = groupEl.dataset.group.split('/')[0];
      const slug = groupEl.dataset.group.split('/')[1];
      const { group } = findGroup(catKey, slug);
      if (!group) { groupEl.classList.add('hidden'); return; }
      const groupHit = !q || group.name.toLowerCase().includes(q)
        || (group.report || '').toLowerCase().includes(q)
        || slug.toLowerCase().includes(q);
      let itemHit = false;
      groupEl.querySelectorAll('.item').forEach((it) => {
        const text = it.textContent.toLowerCase();
        const hit = !q || groupHit || text.includes(q);
        it.classList.toggle('hidden', !hit);
        if (hit) itemHit = true;
      });
      groupEl.classList.toggle('hidden', q ? !(groupHit || itemHit) : false);
      if (q && (groupHit || itemHit)) {
        groupEl.classList.add('open');
        const catEl = groupEl.closest('.cat');
        if (catEl) catEl.classList.remove('collapsed');
      }
    });
    if (!q) {
      // 恢复默认展开状态
      navEl.querySelectorAll('.group').forEach((g) => {
        g.classList.toggle('open', state.openGroups.has(g.dataset.group));
      });
    }
  }, 120);

  searchEl.addEventListener('input', applySearch);

  /* ---------------- 路由 ---------------- */
  function parseHash() {
    const parts = location.hash.replace(/^#\/?/, '').split('/').filter(Boolean);
    if (parts.length >= 3) return { cat: parts[0], slug: parts[1], column: parts[2] };
    if (parts.length === 2) return { cat: parts[0], slug: parts[1], column: null };
    return null;
  }

  async function route() {
    if (!state.manifest) return;
    let target = parseHash();
    if (!target) {
      const cat = state.manifest.categories[0];
      const group = cat.groups[0];
      const first = group.items.find((i) => i.star) || group.items[0];
      target = { cat: cat.key, slug: group.key, column: first.column };
      history.replaceState(null, '', `#/${target.cat}/${target.slug}/${target.column}`);
    }
    let { cat, slug, column } = target;
    let { group } = findGroup(cat, slug);
    if (!group) {
      const c0 = state.manifest.categories[0];
      group = c0.groups[0];
      cat = c0.key; slug = group.key;
      column = (group.items.find((i) => i.star) || group.items[0]).column;
      history.replaceState(null, '', `#/${cat}/${slug}/${column}`);
    }
    if (!column) column = (group.items.find((i) => i.star) || group.items[0]).column;
    if (!group.items.some((i) => i.column === column)) {
      column = (group.items.find((i) => i.star) || group.items[0]).column;
    }
    state.current = { cat, slug, column };
    expandGroup(cat, slug);
    markActive();
    await renderPage(cat, group, column);
  }

  /* ---------------- 页面渲染 ---------------- */
  async function renderPage(catKey, groupMeta, column) {
    const mySeq = ++state.seq;
    disposeCharts();
    contentEl.innerHTML = '<div class="loading"><span class="spinner"></span>正在加载…</div>';
    let group;
    try {
      group = await loadGroup(groupMeta);
    } catch (e) {
      contentEl.innerHTML = `<div class="error-box">数据加载失败：${esc(e.message)}</div>`;
      return;
    }
    if (mySeq !== state.seq) return;

    const cat = state.manifest.categories.find((c) => c.key === catKey);
    const item = group.columns.find((c) => c.column === column) || group.columns[0];
    if (!item) {
      contentEl.innerHTML = '<div class="error-box">该因子没有可用数据。</div>';
      return;
    }
    const m = item.metrics || {};
    const cov = item.coverage || {};
    const dir = String(m.direction || '');
    const isNeg = dir.includes('负向');
    const periodText = cov.firstMonth && cov.lastMonth ? `${cov.firstMonth} ~ ${cov.lastMonth}` : '—';
    const months = m.months || (item.series?.ic?.dates?.length ?? 0);

    const orderedCols = [...group.columns].sort((a, b) => (b.star ? 1 : 0) - (a.star ? 1 : 0));
    const chips = orderedCols.map((c) => `
      <button class="chip ${c.column === item.column ? 'active' : ''}"
              data-col="${esc(c.column)}" title="${esc(c.column)}">
        ${c.star ? '<span class="c-star">★</span>' : ''}${esc(c.label)}
      </button>`).join('');

    const metricDefs = [
      { k: 'rankIC', label: 'Rank IC', fmt: pct, hint: '月度秩相关均值', signed: true },
      { k: 'icir', label: 'ICIR', fmt: num2, hint: 'IC 均值 / 标准差（未年化）', signed: true },
      { k: 'icPosRatio', label: 'IC 为正占比', fmt: pct, hint: isNeg ? '负向因子：低值为强' : '正向因子：高值为强' },
      { k: 'lsAnnual', label: '多空年化', fmt: pct, hint: isNeg ? 'Q10−Q1；有效方向 Q1−Q10' : 'Q10 − Q1 复利年化' },
      { k: 'winRate', label: '月胜率', fmt: pct, hint: '多空收益与均值同号' },
      { k: 'targetAnnual', label: '目标组年化', fmt: pct, hint: isNeg ? '负向因子取 Q1' : '正向因子取 Q10' },
      { k: 'targetMaxDD', label: '目标组最大回撤', fmt: pct, hint: '月末净值口径' },
      { k: 'lsSharpe', label: '多空夏普', fmt: num2, hint: '月度多空收益' },
    ];
    const metricHtml = metricDefs.map((d) => {
      const v = m[d.k];
      const cls = d.signed && isNum(v) ? (Number(v) >= 0 ? 'pos' : 'neg') : '';
      return `<div class="metric">
        <div class="m-label">${d.label}</div>
        <div class="m-value ${cls}">${d.fmt(v)}</div>
        <div class="m-hint">${d.hint}</div>
      </div>`;
    }).join('');

    const summary = md(group.summary || '');
    const logic = md(group.logic || '');
    const report = md(group.report || '');
    const titleText = item.label.startsWith(group.factor) ? group.factor : `${group.factor} · ${item.label}`;

    contentEl.innerHTML = `
      <div class="page-head">
        <div class="crumbs">
          <span>${esc(cat?.name || group.category)}</span>
          <span class="sep">/</span>
          <span>${esc(group.factor)}</span>
          <span class="sep">/</span>
          <span class="cur">${esc(item.label)}</span>
        </div>
        <div class="title-row">
          <h1>${esc(titleText)}</h1>
          <span class="col-name">${esc(item.column)}</span>
          <span class="tag ${isNeg ? 'neg' : 'pos'}">${esc(dir || '方向待定')}</span>
          <span class="tag">目标组 ${esc(m.targetGroup || '—')}</span>
          <span class="tag">${months} 个月</span>
        </div>
        <p class="report-line">${report ? esc(report) : ''}</p>
        <div class="chips">${chips}</div>
      </div>

      <div class="metrics">${metricHtml}</div>

      ${logic ? `<div class="note-card logic-card">
        <div class="note-title">因子逻辑</div>
        <p>${esc(logic)}</p>
      </div>` : ''}

      ${summary ? `<div class="note-card">
        <div class="note-title">复现结论</div>
        <p>${esc(summary)}</p>
      </div>` : ''}

      <div class="chart-grid">
        <section class="card span-2">
          <div class="card-head"><h2>IC 时间序列</h2><span class="hint">月频 Rank IC · 红正蓝负 · 虚线为均值</span></div>
          <div class="chart" id="chart-ic"></div>
        </section>

        <section class="card">
          <div class="card-head"><h2>累计 IC</h2><span class="hint">月频 IC 累加</span></div>
          <div class="chart" id="chart-ic-cum"></div>
        </section>

        <section class="card">
          <div class="card-head"><h2>IC 分布</h2><span class="hint">月频 Rank IC 直方图</span></div>
          <div class="chart" id="chart-ic-hist"></div>
        </section>

        <section class="card span-2">
          <div class="card-head"><h2>十分组累计净值</h2><span class="hint">Q1 = 因子最小，Q10 = 因子最大；月末等权</span></div>
          <div class="chart tall" id="chart-quantile-net"></div>
        </section>

        <section class="card">
          <div class="card-head"><h2>多空组合累计净值</h2><span class="hint">逐期 Q10 − Q1 复利</span></div>
          <div class="chart" id="chart-ls-net"></div>
        </section>

        <section class="card">
          <div class="card-head"><h2>十分组月均收益</h2><span class="hint">次月收益均值</span></div>
          <div class="chart" id="chart-quantile-mean"></div>
        </section>

        <section class="card span-2">
          <div class="card-head"><h2>分年度 Rank IC</h2><span class="hint">按自然年取 IC 均值</span></div>
          <div class="chart short" id="chart-annual"></div>
        </section>
      </div>

      <div class="caliber-card">
        <div class="cal-title">复现口径</div>
        <div class="caliber-grid">
          <div class="cal-item"><b>股票池</b>：全 A（含北交所）；剔除 ST 与上市不足 365 天。</div>
          <div class="cal-item"><b>样本区间</b>：${esc(periodText)}（${months} 个月）。</div>
          <div class="cal-item"><b>调仓</b>：月度，月底计算、次月持有。</div>
          <div class="cal-item"><b>分组</b>：10 组等权；Q1 因子最小，Q10 最大。</div>
          <div class="cal-item"><b>多空</b>：统一记为 Q10 − Q1；负向因子的有效方向为 Q1 − Q10。</div>
          <div class="cal-item"><b>处理</b>：全局 MAD 去极值 + z 标准化；未做行业 / 市值中性化。</div>
          <div class="cal-item"><b>数据列</b>：${esc(item.column)}；日频非空占比 ${pct1(cov.dailyNonNan)}。</div>
          <div class="cal-item"><b>更新</b>：${esc(state.manifest.generatedAt || '—')}。</div>
        </div>
      </div>
    `;

    document.title = `${titleText} · 因子看板`;

    contentEl.querySelectorAll('.chip').forEach((btn) => {
      btn.addEventListener('click', () => {
        location.hash = `#/${catKey}/${groupMeta.key}/${btn.dataset.col}`;
      });
    });

    // 等 DOM 布局完成后再初始化图表
    requestAnimationFrame(() => drawCharts(item));
    window.scrollTo(0, 0);
  }

  /* ---------------- 图表 ---------------- */
  function disposeCharts() {
    state.charts.forEach((c) => { try { c.dispose(); } catch (_) {} });
    state.charts = [];
  }

  function mkChart(id, option) {
    const el = document.getElementById(id);
    if (!el || !window.echarts) return null;
    option.animation = ANIM;
    if (!ANIM) { option.animationDuration = 0; option.animationDurationUpdate = 0; }
    const chart = echarts.init(el, null, { renderer: 'canvas' });
    chart.setOption(option);
    state.charts.push(chart);
    return chart;
  }

  const AXIS_LINE = { lineStyle: { color: '#d7dbe2' } };
  const AXIS_LABEL = { color: '#8b93a0', fontSize: 10 };
  const SPLIT_LINE = { lineStyle: { color: '#eef0f3' } };
  const TOOLTIP = {
    trigger: 'axis',
    backgroundColor: '#fff',
    borderColor: '#dadee5',
    borderWidth: 1,
    padding: [7, 10],
    textStyle: { color: '#151a21', fontSize: 11.5 },
    extraCssText: 'box-shadow:0 2px 8px rgba(16,24,40,.10);border-radius:2px;',
  };
  const GRID = { left: 52, right: 22, top: 28, bottom: 34, containLabel: false };

  function drawCharts(item) {
    if (!window.echarts) return;
    const s = item.series || {};
    const dates = s.ic?.dates || [];
    const ic = s.ic?.values || [];
    const shortDates = dates.map((d) => d.slice(0, 7));

    /* 1. IC 时间序列 */
    mkChart('chart-ic', {
      animationDuration: 450,
      tooltip: {
        ...TOOLTIP,
        formatter: (ps) => {
          const p = ps.find((x) => x.seriesType === 'bar') || ps[0];
          return `${p.axisValue}<br/><span style="color:#9aa3b2">Rank IC</span>&nbsp;<b>${pct(p.value)}</b>`;
        },
      },
      grid: { ...GRID, bottom: 50 },
      xAxis: {
        type: 'category',
        data: shortDates,
        axisLine: AXIS_LINE,
        axisTick: { show: false },
        axisLabel: { ...AXIS_LABEL, hideOverlap: true },
      },
      yAxis: {
        type: 'value',
        axisLabel: { ...AXIS_LABEL, formatter: (v) => pct1(v) },
        splitLine: SPLIT_LINE,
        axisLine: { show: false },
      },
      dataZoom: [
        { type: 'inside', start: 0, end: 100 },
        { type: 'slider', height: 13, bottom: 8, borderColor: '#e7eaf1',
          fillerColor: 'rgba(47,111,237,.10)', handleStyle: { color: '#2f6fed' },
          textStyle: { color: '#9aa3b2', fontSize: 9 } },
      ],
      series: [{
        name: 'Rank IC',
        type: 'bar',
        data: ic.map((v) => ({ value: v, itemStyle: { color: v >= 0 ? '#c0392b' : '#1f4ed8' } })),
        barMaxWidth: 16,
        markLine: {
          silent: true,
          symbol: 'none',
          lineStyle: { color: '#9aa3b2', type: 'dashed', width: 1 },
          label: { position: 'insideStartTop', color: '#5d6673', fontSize: 9.5,
                   backgroundColor: '#fff', padding: [2, 4], borderRadius: 2,
                   formatter: (p) => `均值 ${pct(p.value)}` },
          data: [{ type: 'average' }],
        },
      }],
    });

    /* 2. 累计 IC */
    mkChart('chart-ic-cum', {
      animationDuration: 450,
      tooltip: { ...TOOLTIP, valueFormatter: (v) => nv3(v) },
      grid: GRID,
      xAxis: { type: 'category', data: shortDates, axisLine: AXIS_LINE, axisTick: { show: false }, axisLabel: { ...AXIS_LABEL, hideOverlap: true } },
      yAxis: { type: 'value', axisLabel: { ...AXIS_LABEL }, splitLine: SPLIT_LINE, axisLine: { show: false } },
      series: [{
        name: '累计 IC', type: 'line', data: s.icCum?.values || [],
        symbol: 'none', smooth: false, lineStyle: { width: 1.8, color: '#1f4ed8' },
        areaStyle: { color: 'rgba(31,78,216,.06)' },
        markLine: { silent: true, symbol: 'none', lineStyle: { color: '#c9ced6', type: 'dashed' }, data: [{ yAxis: 0 }], label: { show: false } },
      }],
    });

    /* 3. IC 分布 */
    const edges = s.icHist?.edges || [];
    const counts = s.icHist?.counts || [];
    const bins = edges.slice(0, -1).map((e, i) => `${(e * 100).toFixed(1)}~${(edges[i + 1] * 100).toFixed(1)}%`);
    mkChart('chart-ic-hist', {
      animationDuration: 450,
      tooltip: {
        ...TOOLTIP,
        axisPointer: { type: 'shadow' },
        formatter: (ps) => {
          const p = ps[0];
          const i = p.dataIndex;
          return `${bins[i]}<br/><span style="color:#9aa3b2">月份数</span>&nbsp;<b>${p.value}</b>`;
        },
      },
      grid: GRID,
      xAxis: { type: 'category', data: bins, axisLine: AXIS_LINE, axisTick: { show: false }, axisLabel: { ...AXIS_LABEL, interval: 2, rotate: 0, hideOverlap: true } },
      yAxis: { type: 'value', minInterval: 1, axisLabel: { ...AXIS_LABEL }, splitLine: SPLIT_LINE, axisLine: { show: false } },
      series: [{ name: '月份数', type: 'bar', data: counts, barMaxWidth: 20, itemStyle: { color: '#8094c4' } }],
    });

    /* 4. 十分组累计净值 */
    const qn = s.quantileNet || {};
    const qDates = qn.dates || [];
    const qSeries = [];
    for (let q = 1; q <= 10; q++) {
      const key = `Q${q}`;
      if (!qn[key]) continue;
      const end = q === 1 || q === 10;
      qSeries.push({
        name: key,
        type: 'line',
        data: qn[key],
        symbol: 'none',
        smooth: false,
        lineStyle: { width: end ? 2.2 : 1, color: qColor(q), opacity: end ? 1 : 0.62 },
        emphasis: { focus: 'series', lineStyle: { width: 2.6, opacity: 1 } },
        z: end ? 5 : 2,
      });
    }
    mkChart('chart-quantile-net', {
      animationDuration: 450,
      tooltip: { ...TOOLTIP, valueFormatter: (v) => nv3(v), order: 'valueDesc' },
      legend: { type: 'scroll', top: 0, data: qSeries.map((x) => x.name), textStyle: { color: '#5d6673', fontSize: 10 }, itemWidth: 12, itemHeight: 8 },
      grid: { ...GRID, top: 38, right: 70 },
      xAxis: { type: 'category', data: qDates.map((d) => d.slice(0, 7)), axisLine: AXIS_LINE, axisTick: { show: false }, axisLabel: { ...AXIS_LABEL, hideOverlap: true } },
      yAxis: { type: 'value', scale: true, axisLabel: { ...AXIS_LABEL, formatter: (v) => Number(v).toFixed(2) }, splitLine: SPLIT_LINE, axisLine: { show: false } },
      dataZoom: [{ type: 'inside', start: 0, end: 100 }],
      series: qSeries,
    });

    /* 5. 多空累计净值 */
    const ls = s.longShortNet || {};
    mkChart('chart-ls-net', {
      animationDuration: 450,
      tooltip: { ...TOOLTIP, valueFormatter: (v) => nv3(v) },
      grid: GRID,
      xAxis: { type: 'category', data: (ls.dates || []).map((d) => d.slice(0, 7)), axisLine: AXIS_LINE, axisTick: { show: false }, axisLabel: { ...AXIS_LABEL, hideOverlap: true } },
      yAxis: { type: 'value', scale: true, axisLabel: { ...AXIS_LABEL, formatter: (v) => Number(v).toFixed(2) }, splitLine: SPLIT_LINE, axisLine: { show: false } },
      series: [{
        name: '多空净值', type: 'line', data: ls.values || [], symbol: 'none', smooth: false,
        lineStyle: { width: 1.8, color: '#1f7a5c' },
        areaStyle: { color: 'rgba(31,122,92,.06)' },
        markLine: { silent: true, symbol: 'none', lineStyle: { color: '#c9ced6', type: 'dashed' }, data: [{ yAxis: 1 }], label: { color: '#8b93a0', fontSize: 9, formatter: '1.00' } },
      }],
    });

    /* 6. 十分组月均收益 */
    const qm = s.quantileMean || {};
    const qLabels = [], qVals = [], qColors = [];
    for (let q = 1; q <= 10; q++) {
      const key = `Q${q}`;
      if (!(key in qm)) continue;
      qLabels.push(key); qVals.push(qm[key]); qColors.push(qColor(q));
    }
    mkChart('chart-quantile-mean', {
      animationDuration: 450,
      tooltip: {
        ...TOOLTIP,
        axisPointer: { type: 'shadow' },
        formatter: (ps) => `${ps[0].axisValue}<br/><span style="color:#9aa3b2">月均收益</span>&nbsp;<b>${pct(ps[0].value)}</b>`,
      },
      grid: { ...GRID, top: 30 },
      xAxis: { type: 'category', data: qLabels, axisLine: AXIS_LINE, axisTick: { show: false }, axisLabel: { ...AXIS_LABEL } },
      yAxis: { type: 'value', axisLabel: { ...AXIS_LABEL, formatter: (v) => pct1(v) }, splitLine: SPLIT_LINE, axisLine: { show: false } },
      series: [{
        name: '月均收益', type: 'bar', data: qVals.map((v, i) => ({ value: v, itemStyle: { color: qColors[i] } })),
        barMaxWidth: 24,
        label: { show: true, position: 'top', formatter: (p) => pct(p.value), color: '#5d6673', fontSize: 9 },
      }],
    });

    /* 7. 分年度 IC */
    const annual = s.annualIC || [];
    mkChart('chart-annual', {
      animationDuration: 450,
      tooltip: {
        ...TOOLTIP,
        axisPointer: { type: 'shadow' },
        formatter: (ps) => `${ps[0].axisValue} 年<br/><span style="color:#9aa3b2">Rank IC 均值</span>&nbsp;<b>${pct(ps[0].value)}</b>`,
      },
      grid: { ...GRID, bottom: 26 },
      xAxis: { type: 'category', data: annual.map((x) => String(x.year)), axisLine: AXIS_LINE, axisTick: { show: false }, axisLabel: { ...AXIS_LABEL } },
      yAxis: { type: 'value', axisLabel: { ...AXIS_LABEL, formatter: (v) => pct1(v) }, splitLine: SPLIT_LINE, axisLine: { show: false } },
      series: [{
        name: '年度 IC', type: 'bar',
        data: annual.map((x) => ({ value: x.ic, itemStyle: { color: x.ic >= 0 ? '#c0392b' : '#1f4ed8' } })),
        barMaxWidth: 48,
        label: { show: true, position: 'top', formatter: (p) => pct(p.value), color: '#5d6673', fontSize: 9.5 },
      }],
    });
  }

  /* ---------------- 交互 ---------------- */
  function closeSidebar() {
    sidebarEl.classList.remove('open');
    scrimEl.hidden = true;
  }
  menuBtn?.addEventListener('click', () => {
    sidebarEl.classList.toggle('open');
    scrimEl.hidden = !sidebarEl.classList.contains('open');
  });
  scrimEl?.addEventListener('click', closeSidebar);

  window.addEventListener('hashchange', route);
  window.addEventListener('resize', debounce(() => {
    state.charts.forEach((c) => c.resize());
  }, 120));

  /* ---------------- 启动 ---------------- */
  (async function boot() {
    try {
      await loadManifest();
      document.getElementById('generatedAt').textContent = `更新于 ${state.manifest.generatedAt || '—'}`;
      renderNav();
      await route();
    } catch (e) {
      contentEl.innerHTML = `<div class="error-box">
        初始化失败：${esc(e.message)}<br>
        请确认通过 HTTP 访问（例如在仓库根目录运行 <code>python -m http.server</code> 后打开
        <code>http://localhost:8000/dashboard/</code>），直接双击 index.html 时浏览器会拦截 fetch。
      </div>`;
    }
  })();
})();
