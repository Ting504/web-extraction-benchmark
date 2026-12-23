"""Validate completed snapshot runs and compute page-level means."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from bs4 import BeautifulSoup
from jsonschema import Draft202012Validator

from experiment_lib import compute_metrics

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results/oss"


def validate(folder, run):
    dataset = (folder / "processed/dataset.json").read_bytes()
    assert sha256(dataset).hexdigest() == run["config"]["dataset_sha256"]
    samples = {s["page_id"]: s for s in json.loads(dataset)}
    rows = run["rows"]
    assert len(rows) == len(samples) == 100
    assert {r["page_id"] for r in rows} == set(samples)
    for row in rows:
        sample = samples[row["page_id"]]
        snapshot = (folder / "raw_html" / (row["page_id"] + ".html")).read_text()
        assert sha256(snapshot.encode()).hexdigest() == row["html_sha256"]
        assert row["url"] == sample["url"]
        validator = Draft202012Validator(sample["answer_schema"])
        validator.validate(sample["gold_answer"])
        if folder.name == "dataset_simple_v2":
            nodes = BeautifulSoup(snapshot, "html.parser").select(sample["selector"])
            assert [n.get_text(" ", strip=True) for n in nodes[:5]] == sample["gold_answer"]["items"]
        assert row["schema_valid"] == validator.is_valid(row["prediction"])
        answer = row["prediction"] if row["status"] == "ok" else {"items": []}
        for key, value in compute_metrics(sample["gold_answer"], answer).items():
            assert row[key] == value, (row["page_id"], key)
    return rows


def main():
    lines = [
        "# 历史评测：Hard 与 Simple v2（商品及新闻，不含政府网页）",
        "",
        "每组 100 页，同一数据集使用相同的 HTML 快照、中文查询、字段约束和回答模型。评测从已有 HTML 开始，不包含在线抓取、浏览器导航或反爬处理。",
        "",
        "| 数据集 | 框架 | 返回 items | Schema 合格 | 合格且非空 | 完全匹配 | Precision | Recall | F1 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    configs = {}
    breakdown = [
        "",
        "## 历史 Simple v2 分项结果",
        "",
        "| 方法 | 页面类型 | 合格且非空 | 完全匹配 | F1 |",
        "|---|---|---:|---:|---:|",
    ]
    for name, folder in [("hard", "dataset"), ("simple", "dataset_simple_v2")]:
        methods = ["crawl4ai", "firecrawl"]
        if name == "simple":
            methods.append("recursive_dom")
        for method in methods:
            run = json.loads((RESULTS / name / (method + ".json")).read_text())
            assert run["config"]["method"] == method
            config = (run["config"]["version"], run["config"]["model"])
            assert configs.setdefault(method, config) == config
            rows = validate(ROOT / folder, run)
            ok = sum(r["status"] == "ok" for r in rows)
            valid = sum(r["schema_valid"] for r in rows)
            nonempty = sum(bool(r["schema_valid"] and r["prediction"]["items"]) for r in rows)
            em = sum(r["exact_match"] for r in rows)
            scores = " | ".join(f"{mean(r[k] for r in rows):.4f}" for k in ("precision", "recall", "f1"))
            lines.append(f"| [{name}]({name}/{method}.json) | {method} | {ok}% | {valid}% | {nonempty}% | {em:.0f}% | {scores} |")
            if name == "simple":
                for prefix, label in [("books_", "商品价格"), ("news_", "新闻标题")]:
                    group = [r for r in rows if r["page_id"].startswith(prefix)]
                    assert len(group) == 50
                    count = sum(bool(r["schema_valid"] and r["prediction"]["items"]) for r in group)
                    matches = sum(r["exact_match"] for r in group)
                    f1 = mean(r["f1"] for r in group)
                    breakdown.append(f"| {method} | {label} | {count}/50 | {matches:.0f}/50 | {f1:.4f} |")
            print(name, method, Counter(r.get("error", "ok")[:20] for r in rows))
    assert len({model for _, model in configs.values()}) == 1
    lines.extend(breakdown)
    lines.extend([
        "",
        "## 评分口径",
        "",
        "- 返回 items 指适配后得到含 items 数组的根对象。结构化成功率按完整 Schema 校验通过的页数计算，允许空数组。合格且非空另列。",
        "- 完全匹配和逐页平均 Precision、Recall、F1 沿用 experiment_lib.compute_metrics。失败页记零。忽略大小写和列表顺序，保留重复项。Markdown 标记、链接和字段文本差异可能导致失分。",
        "- Hard 沿用长文档 100 页。Simple 为本次新采集的 Books to Scrape 商品列表和 Hacker News 历史列表各 50 页，分别取前五个价格、前五个标题。标准答案由 DOM 选择器生成。只有两种页面模板，不能替代旧 Sample 的历史成绩。",
        "",
        "## 实验配置",
        "",
        f"- 回答模型为 `{configs['crawl4ai'][1]}`。均使用原实验的严格抽取要求。各方法使用自身提示模板和解析逻辑。",
        f"- Crawl4AI {configs['crawl4ai'][0]} 使用 LXMLWebScrapingStrategy、DefaultMarkdownGenerator 和 LLMExtractionStrategy。关闭分块，整页抽取。合并返回块中的 items，缺少 items 或返回错误块按失败处理。",
        f"- 自托管 Firecrawl 构建 `{configs['firecrawl'][0]}` 使用 /v2/parse 上传 HTML，指定 JSON 格式、Schema 并在提示中重述 Schema。首次两页配置试跑另存于 firecrawl_pilot_before_schema_prompt.json，不计入正式结果。",
        "- 历史 Simple v2 的 recursive_dom 在查询改写、节点选择、最终抽取三个阶段共用 35B 客户端，最终输出最多尝试 5 次。旧 Hard 的递归方法在节点选择和生成答案时使用了 9B，本表未纳入旧结果。",
        "- 各方法内部重试与提示模板存在差异，表中记录完整流程表现。五组结果均已按页面 ID、数据集及 HTML 哈希、Schema 和逐页分数复核。",
    ])
    (RESULTS / "report_zh.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[6:11]))


if __name__ == "__main__":
    main()
