# -*- coding: utf-8 -*-
"""把两篇 Markdown 文档构建成看板内的静态 HTML 页面。

- 数据源：仓库根目录 行情数据/README.md
- 回测框架：dashboard/content/framework.md（整理自博客文章）

生成：
  dashboard/data-source.html
  dashboard/framework.html

公式用 KaTeX 在浏览器端渲染；页面所需 KaTeX 已放在 dashboard/vendor/katex/。
"""
import html
import os
import re

import markdown

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
DASH = os.path.join(ROOT, 'dashboard')

TEMPLATE = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{{TITLE}} · 卖方量化因子复现</title>
  <link rel="stylesheet" href="assets/style.css">
  <link rel="stylesheet" href="assets/doc.css">
  <link rel="stylesheet" href="vendor/katex/katex.min.css">
</head>
<body class="doc-page">
  <header class="topbar">
    <a class="brand" href="index.html">
      <span class="brand-mark">F</span>
      <span class="brand-text"><span class="brand-title">卖方量化因子复现</span></span>
    </a>
    <nav class="topnav" aria-label="站点导航">
      <a class="topnav-link" href="index.html">因子看板</a>
      <a class="topnav-link {{ACTIVE_DATA}}" href="data-source.html">数据源</a>
      <a class="topnav-link {{ACTIVE_FW}}" href="framework.html">回测框架</a>
      <a class="topnav-link" href="https://jianglang740.github.io/my-blog/">技术博客</a>
    </nav>
  </header>

  <main class="doc-main">
    <div class="doc-wrap">
      <aside class="doc-side">
        <div class="doc-side-title">本页目录</div>
        {{TOC}}
        <div class="doc-side-foot">{{SOURCE_NOTE}}</div>
      </aside>

      <article class="doc-body">
        <div class="doc-hero">
          <div class="doc-eyebrow">{{EYEBROW}}</div>
          <h1>{{HERO_TITLE}}</h1>
          <p class="doc-sub">{{SUBTITLE}}</p>
          <div class="doc-meta">{{META}}</div>
          <a class="doc-repo" href="{{REPO}}" target="_blank" rel="noopener">{{REPO_LABEL}} ↗</a>
        </div>

        <details class="toc-mobile">
          <summary>本页目录</summary>
          {{TOC}}
        </details>

        <div class="doc-content" id="doc-content">{{HTML}}</div>

        <div class="doc-end"><a href="index.html">← 返回因子看板</a></div>
      </article>
    </div>
  </main>

  <script src="vendor/katex/katex.min.js"></script>
  <script src="vendor/katex/contrib/auto-render.min.js"></script>
  <script>
    renderMathInElement(document.getElementById('doc-content'), {
      delimiters: [
        { left: '$$', right: '$$', display: true },
        { left: '$', right: '$', display: false }
      ],
      throwOnError: false
    });
  </script>
</body>
</html>
"""


def strip_front_matter(text):
    return re.sub(r'^---\s*\n.*?\n---\s*\n+', '', text, count=1, flags=re.S)


def strip_first_h1(text):
    return re.sub(r'^\s*#\s+[^\n]*\n+', '', text, count=1)


def protect_math(text):
    store = []

    def block(m):
        store.append(('block', m.group(0)))
        return '\n\nMATHBLOCK%dTOKEN\n\n' % (len(store) - 1)

    def inline(m):
        store.append(('inline', m.group(0)))
        return 'MATHINLINE%dTOKEN' % (len(store) - 1)

    text = re.sub(r'\$\$(.+?)\$\$', block, text, flags=re.S)
    text = re.sub(r'(?<!\\)\$(?!\$)([^$\n]+?)(?<!\\)\$', inline, text)
    return text, store


def restore_math(html_text, store):
    for i, (kind, tex) in enumerate(store):
        esc = html.escape(tex)
        if kind == 'block':
            div = '<div class="math-display">%s</div>' % esc
            html_text = html_text.replace('<p>MATHBLOCK%dTOKEN</p>' % i, div)
            html_text = html_text.replace('MATHBLOCK%dTOKEN' % i, div)
        else:
            html_text = html_text.replace('MATHINLINE%dTOKEN' % i,
                                          '<span class="math-inline">%s</span>' % esc)
    return html_text


def render(md_text, use_math=False, drop_first_h1=False):
    text = strip_front_matter(md_text)
    if drop_first_h1:
        text = strip_first_h1(text)
    store = []
    if use_math:
        text, store = protect_math(text)
    md = markdown.Markdown(
        extensions=['tables', 'fenced_code', 'sane_lists', 'toc'],
        extension_configs={'toc': {'toc_depth': '2-3'}},
    )
    body = md.convert(text)
    toc = md.toc
    if use_math:
        body = restore_math(body, store)
        toc = restore_math(toc, store)
    return body, toc


def chips(items):
    return ''.join('<span class="doc-chip">%s</span>' % html.escape(x) for x in items)


PAGES = [
    dict(
        out='data-source.html',
        title='数据源',
        eyebrow='DATA SOURCE',
        hero_title='数据源',
        subtitle='第三方全 A 行情集：1 分钟线 + 日线 + 码表。'
                 '本看板所有因子与回测只读自仓库根目录 <code>行情数据/</code>，不做任何改写。',
        meta=['2009-01-05 ~ 2026-10-23', '38.1 GiB', '冻结数据', '全 A 含已退市'],
        repo='https://github.com/jianglang740/full-market-a-share-market-data.git',
        repo_label='数据仓库 GitHub',
        source_note='内容来源：<code>行情数据/README.md</code>',
        md_path=os.path.join(ROOT, '行情数据', 'README.md'),
        use_math=False,
        drop_first_h1=True,
        active_data='active',
        active_fw='',
    ),
    dict(
        out='framework.html',
        title='回测框架',
        eyebrow='BACKTEST FRAMEWORK',
        hero_title='A股单因子回测框架拆解',
        subtitle='从两份 parquet 到 IC 法分层回测；对应仓库根目录 '
                 '<code>通用初步回测框架（两份面板数据）.py</code>。',
        meta=['390 行', '10 个函数', 'IC + 分层', '月度 / 日频'],
        repo='https://github.com/jianglang740/fct_backtest.git',
        repo_label='框架仓库 GitHub',
        source_note='整理自博客文章《A股单因子回测框架拆解》',
        md_path=os.path.join(DASH, 'content', 'framework.md'),
        use_math=True,
        drop_first_h1=False,
        active_data='',
        active_fw='active',
    ),
]


def main():
    for page in PAGES:
        with open(page['md_path'], encoding='utf-8') as f:
            md_text = f.read()
        body, toc = render(md_text, page['use_math'], page['drop_first_h1'])
        out = (TEMPLATE
               .replace('{{TITLE}}', page['title'])
               .replace('{{ACTIVE_DATA}}', page['active_data'])
               .replace('{{ACTIVE_FW}}', page['active_fw'])
               .replace('{{EYEBROW}}', page['eyebrow'])
               .replace('{{HERO_TITLE}}', page['hero_title'])
               .replace('{{SUBTITLE}}', page['subtitle'])
               .replace('{{META}}', chips(page['meta']))
               .replace('{{REPO}}', page['repo'])
               .replace('{{REPO_LABEL}}', page['repo_label'])
               .replace('{{SOURCE_NOTE}}', page['source_note'])
               .replace('{{TOC}}', toc)
               .replace('{{HTML}}', body))
        path = os.path.join(DASH, page['out'])
        with open(path, 'w', encoding='utf-8') as f:
            f.write(out)
        print('wrote %s  (%d KB)' % (os.path.relpath(path, ROOT), len(out.encode('utf-8')) // 1024))


if __name__ == '__main__':
    main()
