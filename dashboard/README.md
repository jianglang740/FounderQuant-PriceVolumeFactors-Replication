# 因子看板（只读静态站点）

本目录是「卖方量化因子复现」项目的**只读因子看板**。前端是纯静态 HTML + ECharts，
图表数据由仓库内的回测结果重新导出，口径完全沿用两个子项目的复现规范，不套用聚宽口径。

- 顶部导航：**因子看板 / 数据源 / 回测框架 / 技术博客**（技术博客为外链）
- 因子看板：左侧两大类别 → 因子 → **全部子因子（结果因子 + 过程因子）**；右侧指标卡 + 交互式图表
  （IC 时序 / 累计 IC / IC 分布 / 十分组净值 / 多空净值 / 分组月均 / 分年度 IC）
- 数据源：展示 `行情数据/README.md` 全文，并链接数据仓库
- 回测框架：整理自博客文章《A股单因子回测框架拆解》，并链接框架仓库
- 口径：全 A（含北交所）、月度调仓、全局 MAD/z、未做行业/市值中性化；样本区间按各子项目实际结果展示

## 目录结构

```
dashboard/
├── index.html                 # 因子看板
├── data-source.html           # 数据源文档页（构建产物）
├── framework.html             # 回测框架文档页（构建产物）
├── assets/
│   ├── app.js                 # 路由、侧栏、ECharts 渲染
│   ├── style.css              # 看板样式
│   └── doc.css                # 文档页样式
├── content/
│   └── framework.md           # 回测框架文章（整理自博客，供构建用）
├── vendor/
│   ├── echarts.min.js         # ECharts 5.5.1
│   └── katex/                 # KaTeX（文档页公式）
├── data/
│   ├── manifest.json          # 类别 / 因子 / 子因子索引
│   ├── fangzheng/*.json       # 方正 15 个因子
│   └── huatai/*.json          # 华泰 6 个大类
├── build/
│   ├── export_data.py         # 图表数据导出（复用仓库唯一回测框架）
│   └── build_docs.py          # 数据源 / 回测框架文档页构建
├── serve.py                   # 本地预览
└── .nojekyll                  # GitHub Pages：跳过 Jekyll
```

## 本地预览

```bash
# 仓库根目录
python dashboard/serve.py                 # http://127.0.0.1:8000/
# 或者
python -m http.server 8000 --directory dashboard
```

> 必须通过 HTTP 打开。直接双击 `index.html` 时浏览器会拦截 `fetch`，页面会给出提示。

## 重新导出图表数据

当因子的 `fct_df.parquet` 或回测结果更新后：

```bash
/opt/anaconda3/bin/python dashboard/build/export_data.py
```

脚本会：

1. 逐个因子目录读取 `fct_df.parquet` 与 `code/data_loader.py`；
2. 用仓库根目录的《通用初步回测框架（两份面板数据）.py》重放月度回测
   （月底截面、`close_adj` 下移一个月、`rank(method='first')` 等频分组）；
3. 导出 IC 序列、累计 IC、十分组净值、多空净值、分组月均、分年度 IC、IC 分布；
4. 汇总指标直接取各目录的 `回测结果/月度回测结果汇总.csv`；
5. 重写 `data/manifest.json` 与 `data/<cat>/<slug>.json`。

新增因子目录时，只需在 `export_data.py` 顶部的 `GROUPS` 中补一行（slug / 目录名 / 标签），
再重跑即可。

## 重新构建文档页

「数据源」页读取仓库根目录 `行情数据/README.md`；「回测框架」页读取
`dashboard/content/framework.md`（整理自博客文章）。两页的目录、公式（KaTeX）、
代码块与表格都在构建时生成：

```bash
/opt/anaconda3/bin/python dashboard/build/build_docs.py
```

输出 `dashboard/data-source.html` 与 `dashboard/framework.html`。

## 部署到 GitHub Pages

推荐使用 GitHub Actions（不污染主分支的构建产物）：

1. 在仓库设置 **Settings → Pages → Build and deployment → Source** 选择 **GitHub Actions**；
2. 新建 `.github/workflows/pages.yml`：

```yaml
name: Deploy factor dashboard
on:
  push:
    branches: [main]
    paths: ['dashboard/**']
  workflow_dispatch:
permissions:
  contents: read
  pages: write
  id-token: write
concurrency:
  group: pages
  cancel-in-progress: true
jobs:
  deploy:
    runs-on: ubuntu-latest
    environment:
      name: github-pages
      url: ${{ steps.deployment.outputs.page_url }}
    steps:
      - uses: actions/checkout@v4
      - uses: actions/upload-pages-artifact@v3
        with:
          path: dashboard
      - id: deployment
        uses: actions/deploy-pages@v4
```

部署后链接形如：

```
https://<用户名>.github.io/SellSide-Multifactor-Replication/
```

另一个更简单的方案：把 `dashboard/` 下的内容复制到仓库的 `docs/`，然后在
**Settings → Pages** 选择 **Deploy from a branch → main /docs**。两种方式都可用，
前者更适合以后自动更新。

## 口径与数据来源

- **方正金工高频量价因子**：15 个因子、92 列（含过程因子），样本按各因子实际回测结果展示；
- **华泰证券大类因子**：6 个大类、67 列，样本约 2016–2026；
- 所有图表数值来自 `月度回测结果汇总.csv` 与用同一框架重放的月度序列；
- 股票池、调仓、分组、多空方向等口径写在每页底部的「复现口径（本项目，非聚宽）」中。
