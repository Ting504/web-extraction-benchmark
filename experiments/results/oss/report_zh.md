# 历史评测：Hard 与 Simple v2（商品及新闻，不含政府网页）

每组 100 页，同一数据集使用相同的 HTML 快照、中文查询、字段约束和回答模型。评测从已有 HTML 开始，不包含在线抓取、浏览器导航或反爬处理。

| 数据集 | 框架 | 返回 items | Schema 合格 | 合格且非空 | 完全匹配 | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| [hard](hard/crawl4ai.json) | crawl4ai | 93% | 93% | 93% | 15% | 0.2159 | 0.2221 | 0.2175 |
| [hard](hard/firecrawl.json) | firecrawl | 98% | 98% | 98% | 16% | 0.2490 | 0.2618 | 0.2530 |
| [simple](simple/crawl4ai.json) | crawl4ai | 100% | 100% | 100% | 81% | 0.9540 | 0.9540 | 0.9540 |
| [simple](simple/firecrawl.json) | firecrawl | 100% | 100% | 100% | 95% | 0.9900 | 0.9900 | 0.9900 |
| [simple](simple/recursive_dom.json) | recursive_dom | 100% | 100% | 100% | 97% | 0.9940 | 0.9940 | 0.9940 |

## 历史 Simple v2 分项结果

| 方法 | 页面类型 | 合格且非空 | 完全匹配 | F1 |
|---|---|---:|---:|---:|
| crawl4ai | 商品价格 | 50/50 | 50/50 | 1.0000 |
| crawl4ai | 新闻标题 | 50/50 | 31/50 | 0.9080 |
| firecrawl | 商品价格 | 50/50 | 50/50 | 1.0000 |
| firecrawl | 新闻标题 | 50/50 | 45/50 | 0.9800 |
| recursive_dom | 商品价格 | 50/50 | 50/50 | 1.0000 |
| recursive_dom | 新闻标题 | 50/50 | 47/50 | 0.9880 |

## 评分口径

- 返回 items 指适配后得到含 items 数组的根对象。结构化成功率按完整 Schema 校验通过的页数计算，允许空数组。合格且非空另列。
- 完全匹配和逐页平均 Precision、Recall、F1 沿用 experiment_lib.compute_metrics。失败页记零。忽略大小写和列表顺序，保留重复项。Markdown 标记、链接和字段文本差异可能导致失分。
- Hard 沿用长文档 100 页。Simple 为本次新采集的 Books to Scrape 商品列表和 Hacker News 历史列表各 50 页，分别取前五个价格、前五个标题。标准答案由 DOM 选择器生成。只有两种页面模板，不能替代旧 Sample 的历史成绩。

## 实验配置

- 回答模型为 `qwen3.5-35b-a3b`。均使用原实验的严格抽取要求。各方法使用自身提示模板和解析逻辑。
- Crawl4AI 0.8.0 使用 LXMLWebScrapingStrategy、DefaultMarkdownGenerator 和 LLMExtractionStrategy。关闭分块，整页抽取。合并返回块中的 items，缺少 items 或返回错误块按失败处理。
- 自托管 Firecrawl 构建 `97f726cb4723b3c6c4733a5e4d0763b5d24d7208` 使用 /v2/parse 上传 HTML，指定 JSON 格式、Schema 并在提示中重述 Schema。首次两页配置试跑另存于 firecrawl_pilot_before_schema_prompt.json，不计入正式结果。
- 历史 Simple v2 的 recursive_dom 在查询改写、节点选择、最终抽取三个阶段共用 35B 客户端，最终输出最多尝试 5 次。旧 Hard 的递归方法在节点选择和生成答案时使用了 9B，本表未纳入旧结果。
- 各方法内部重试与提示模板存在差异，表中记录完整流程表现。五组结果均已按页面 ID、数据集及 HTML 哈希、Schema 和逐页分数复核。
