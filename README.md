# 网页结构化信息抽取评测

本仓库包含 200 个网页快照、查询、JSON Schema、参考答案、抽取与评分代码，以及已保存的逐页预测。无需下载模型权重。测试从 HTML 快照开始，不评估在线抓取或反爬能力。

## 快速验证（不调用模型）

使用 Python 3.11。已在仓库根目录时跳过前两行。安装依赖后可离线验证。

```bash
git clone https://github.com/Ting504/web-extraction-benchmark.git
cd web-extraction-benchmark
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python experiments/report_oss.py
```

上述命令按页面 ID、URL、数据与快照 SHA-256、Schema 和逐页指标检查五组完整实验，并重新生成[正式报告](experiments/results/oss/report_zh.md)。不要用 `python -O`，它会跳过断言。报告读取归档结果，不会发起推理。

## 数据与代码

| 路径 | 内容 |
| --- | --- |
| [Hard](experiments/dataset/processed/dataset.json) | 100 个长技术文档。5 个种子页，另有 95 个 Python 文档页。含问题、证据、字段约束、参考答案及难点说明。问题与答案由模型辅助生成。 |
| [Simple v2](experiments/dataset_simple_v2/processed/dataset.json) | Books to Scrape 商品列表 50 页和 Hacker News 历史列表 50 页，分别取前五个价格和前五个新闻标题。用 CSS 选择器生成答案。仅有两种模板，非早期 Sample。 |
| [experiments](experiments/) | 数据采集、构造、实验入口和指标计算。每个数据集下的 raw_html 按 page_id 对应网页。Hard 的 processed 还含逐页正文、提纲与清单。 |
| [web_info_extract](web_info_extract/) · [html_node](html_node/) · [base](base/) · [prompt](prompt/) | 递归 DOM 抽取、节点表示、模型客户端和提示词。 |
| [results](experiments/results/) | 归档数据。各次实验的版本标识对应原始运行时的代码或镜像，发布副本已移除本机路径、密钥与调试示例。 |

快照仅作评测输入，来源 URL 在每条样本中。原始网页内容归各自权利人所有。复现请使用现有快照，网页重新采集后可能发生变化。若需构造新数据，请在独立副本的空数据目录中运行 `fetch_pages.py`、`build_dataset.py` 或 `collect_simple_v2.py`，不要覆盖归档。

## 已完成结果

| 数据集 | 方法 | 模型 | Precision | Recall | F1 | Exact Match |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Hard | Crawl4AI | Qwen3.5-35B-A3B | 0.2159 | 0.2221 | 0.2175 | 15% |
| Hard | Firecrawl | Qwen3.5-35B-A3B | 0.2490 | 0.2618 | 0.2530 | 16% |
| Hard | Direct Outline | Qwen3.5-35B-A3B | 0.3124 | 0.3366 | 0.3200 | 24% |
| Hard | Keyword Chunk | Qwen3.5-35B-A3B | 0.3314 | 0.3478 | 0.3332 | 26% |
| Hard | Recursive DOM | Qwen4-35B-A3B | 0.4189 | 0.4423 | 0.4244 | 29% |
| Simple v2 | Crawl4AI | Qwen3.5-35B-A3B | 0.9540 | 0.9540 | 0.9540 | 81% |
| Simple v2 | Firecrawl | Qwen3.5-35B-A3B | 0.9900 | 0.9900 | 0.9900 | 95% |
| Simple v2 | Recursive DOM | Qwen3.5-35B-A3B | 0.9940 | 0.9940 | 0.9940 | 97% |

每行 100 页。按 [compute_metrics](experiments/experiment_lib.py) 对每页答案项规范化后计算 Precision、Recall、F1，再取页面均值。忽略大小写、空白差异和列表顺序，保留重复项。Exact Match 指规范化后整页完全匹配。错误页计零。Schema 合格只代表输出结构正确。

- [历史 Hard](experiments/results/hard_historical.json) 中的 Direct Outline 和 Keyword Chunk 是自研基线，不调用 Crawl4AI 或 ScrapeGraphAI。历史汇总已按逐页记录重算。历史 Recursive DOM 在查询改写用 35B，在选节点和生成答案用 9B，补跑过 9 个失败样本（F1 0.4396，EM 25%），不可当作纯 35B 结果。
- [模型对比](experiments/results/model_comparison/hard/qwen/) 中 Qwen4 完成 100 页。9B 只有 39 页有效尝试，另有 6 页因额度不足中断，保留错误记录，不列入上表。纯 Qwen3.5-35B-A3B 的 Hard 递归组未完成。不同模型、正文预处理和重试策略的结果不能单独归因于算法。
- Firecrawl 的两页配置试跑另存于 `firecrawl_pilot_before_schema_prompt.json`，不计入正式评测。

## 重新运行（调用外部模型，产生费用）

以下均在本目录执行。先通过终端或密钥管理器设置环境变量 `WCODE_API_KEY`。默认接口为 `https://wcode.net/api/gpt/v1`，会向该服务发送页面内容和查询。不要将密钥写入仓库。新结果写入 `experiments/runs/`，与归档隔离。同一命令续跑时会跳过已记录的页面，包括失败页。

```bash
# 每组可先加 --pilot 只测首尾两页，再去掉该参数补全
python -m experiments.benchmark_oss recursive_dom hard --model qwen3.5-35b-a3b --workers 6 --pilot
python -m experiments.benchmark_oss recursive_dom hard --model qwen3.5-35b-a3b --workers 6
python -m experiments.benchmark_oss recursive_dom simple --workers 6

# 同时测试 Direct Outline、Keyword Chunk 和基于预处理正文的 Recursive DOM
python experiments/run_experiment.py

# Crawl4AI：使用其 HTML 清洗、Markdown 转换和 LLM 抽取组件
python -m pip install crawl4ai==0.8.0
python -m experiments.benchmark_oss crawl4ai hard
python -m experiments.benchmark_oss crawl4ai simple
```

`--model` 仅用于 Recursive DOM，可改为 `qwen/qwen4-35b-a3b` 或 `qwen/qwen3.5-9b`。三个阶段共用指定模型，最终输出最多尝试 5 次。使用该参数时结果写入 `experiments/runs/model_comparison/<数据集>/<模型 ID>/`，否则写入 `experiments/runs/oss/`。本地绘图脚本 `plot_assumed_100_results.py` 读取新运行的 `runs/experiment_results.json`，另需 matplotlib、numpy 和 seaborn。

### 自托管 Firecrawl

安装 Docker Compose，使用本目录的配置启动服务。等待 API 就绪后再运行评测。端口仅映射到本机 33002。归档构建为 `97f726cb4723b3c6c4733a5e4d0763b5d24d7208`。Compose 使用 latest，请记录实际镜像版本，不要把新版本标成归档版本。

```bash
docker compose -f experiments/firecrawl.oss.yml up -d
docker compose -f experiments/firecrawl.oss.yml ps
export FIRECRAWL_VERSION="$(docker compose -f experiments/firecrawl.oss.yml images -q api)"
python -m experiments.benchmark_oss firecrawl hard
python -m experiments.benchmark_oss firecrawl simple
docker compose -f experiments/firecrawl.oss.yml down
```
