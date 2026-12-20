from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

from experiment_lib import (
    EXTRACTOR_MODEL_NAME,
    PROCESSED_ROOT,
    RESULTS_ROOT,
    average_metric,
    build_extractor_llm,
    compute_metrics,
    direct_outline_extract,
    ensure_experiment_dirs,
    keyword_chunk_extract,
)
from true_recursive_acquisition_runner import run_true_recursive_acquisition


METHOD_ORDER = ["direct_outline", "keyword_chunk", "recursive_dom"]
METHOD_DISPLAY_NAMES = {
    "direct_outline": "Direct Outline",
    "keyword_chunk": "Keyword Chunk",
    "recursive_dom": "Our Method",
}

STRICT_OUTPUT_SUFFIX = """

额外抽取约束：
1. 输出值必须保持原文语言，不要翻译。
2. 函数名、方法名、签名、常量名、选项名、表格单元格内容尽量逐字复制原文，保留括号、星号、逗号、大小写、引号和特殊符号。
3. 描述字段尽量直接截取原文，不要改写、总结、扩写或意译。
4. 若原文是 `median()`，不要写成 `median`；若原文带引号，也尽量保留引号。
5. 只在证据明确支持时输出；不要补充额外解释。
""".strip()


def build_strict_query(query: str) -> str:
    return f"{query}\n\n{STRICT_OUTPUT_SUFFIX}"


def run_single_method(
    method_name: str,
    sample: Dict[str, Any],
    page: Dict[str, Any],
) -> Dict[str, Any]:
    answer_schema = sample["answer_schema"]
    query = sample["query"]
    strict_query = build_strict_query(query)
    try:
        if method_name == "recursive_dom":
            prediction = run_true_recursive_acquisition(
                query=strict_query,
                answer_schema=answer_schema,
                url=sample["url"],
                html=page["main_html"],
                min_frontier_candidates=8,
                max_frontier_candidates=16,
                max_frontier_depth=3,
                max_node_str_num=380,
                llm_timeout=180.0,
            )
        else:
            llm_client = build_extractor_llm()
            if method_name == "keyword_chunk":
                prediction = keyword_chunk_extract(
                    llm_client=llm_client,
                    query=strict_query,
                    answer_schema=answer_schema,
                    outline_text=page["outline_text"],
                )
            else:
                prediction = direct_outline_extract(
                    llm_client=llm_client,
                    query=strict_query,
                    answer_schema=answer_schema,
                    outline_text=page["outline_text"],
                )
        metrics = compute_metrics(sample["gold_answer"], prediction)
        return {
            "status": "ok",
            "prediction": prediction,
            **metrics,
        }
    except Exception as exc:
        return {
            "status": "error",
            "prediction": {"items": []},
            "error": str(exc),
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "exact_match": 0.0,
        }


def row_key(row: Dict[str, Any]) -> Tuple[str, str]:
    return row["page_id"], row["method"]


def load_existing_rows() -> List[Dict[str, Any]]:
    partial_path = RESULTS_ROOT / "experiment_results.partial.json"
    if partial_path.exists():
        return json.loads(partial_path.read_text(encoding="utf-8")).get("rows", [])
    return []


def save_partial(rows: List[Dict[str, Any]]) -> None:
    partial_path = RESULTS_ROOT / "experiment_results.partial.json"
    partial_path.write_text(json.dumps({"rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")


def summarize(rows: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    materialized = list(rows)
    summary_rows: List[Dict[str, Any]] = []
    for method_name in METHOD_ORDER:
        method_rows = [row for row in materialized if row["method"] == method_name]
        ok_rows = [row for row in method_rows if row["status"] == "ok"]
        summary_rows.append(
            {
                "method": method_name,
                "display_name": METHOD_DISPLAY_NAMES[method_name],
                "avg_f1": average_metric(method_rows, "f1"),
                "avg_exact_match": average_metric(method_rows, "exact_match"),
                "success_rate": len(ok_rows) / len(method_rows) if method_rows else 0.0,
            }
        )
    return summary_rows


def build_report(rows: List[Dict[str, Any]], summary_rows: List[Dict[str, Any]], dataset_size: int) -> str:
    lines = [
        "# 长网页真实实验报告",
        "",
        f"- 实验页面数：{dataset_size}",
        "- 数据来源：5 个原始困难页 + 95 个新增真实网页",
        f"- 抽取模型：`{EXTRACTOR_MODEL_NAME}`",
        "- 数据构造模型：`qwen/qwen3.6-27b`",
        "- `recursive_dom` 方法直接调用 `web_info_extract/recursive_acquisition.py` 的真实实现",
        "",
        "## 总体结果",
        "",
        "| 方法 | 平均 F1 | 平均 Exact Match | Success Rate |",
        "| --- | ---: | ---: | ---: |",
    ]
    for row in summary_rows:
        lines.append(
            f"| {row['display_name']} | {row['avg_f1']:.4f} | {row['avg_exact_match']:.4f} | {row['success_rate']:.4f} |"
        )

    lines.extend(["", "## 方法说明", ""])
    lines.extend(
        [
            "- `Direct Outline`：直接把整页提纲输入模型，要求一步输出结构化答案。",
            "- `Keyword Chunk`：先用轻量关键词匹配选择最相关文本块，再让模型基于候选块抽取答案。",
            "- `Our Method`：使用真实 `recursive_acquisition.py` 流程递归选择网页节点并完成最终抽取。",
            "",
            "## 逐方法表现",
            "",
        ]
    )

    for method_name in METHOD_ORDER:
        method_rows = [row for row in rows if row["method"] == method_name]
        ok_rows = [row for row in method_rows if row["status"] == "ok"]
        error_rows = [row for row in method_rows if row["status"] != "ok"]
        lines.append(f"### {METHOD_DISPLAY_NAMES[method_name]}")
        lines.append(f"- 成功页数：{len(ok_rows)} / {len(method_rows)}")
        lines.append(f"- 错误页数：{len(error_rows)}")
        lines.append(
            f"- 平均 F1：{average_metric(method_rows, 'f1'):.4f}，平均 Exact Match：{average_metric(method_rows, 'exact_match'):.4f}"
        )
        if error_rows:
            lines.append("- 失败页面示例：")
            for row in error_rows[:5]:
                lines.append(f"  - `{row['page_id']}`：{row.get('error', 'unknown error')}")
        lines.append("")

    return "\n".join(lines)


def build_rows_for_tasks(
    tasks: List[Tuple[Dict[str, Any], Dict[str, Any], str]],
    max_workers: int,
    accumulated_rows: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    new_rows: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_map = {
            executor.submit(run_single_method, method_name, sample, page): (sample, method_name)
            for sample, page, method_name in tasks
        }
        for future in as_completed(future_map):
            sample, method_name = future_map[future]
            result = future.result()
            print(
                f"[done] {sample['page_id']} / {method_name} / "
                f"status={result['status']} / f1={result['f1']:.3f}"
            )
            row = (
                {
                    "page_id": sample["page_id"],
                    "url": sample["url"],
                    "source": sample.get("source", ""),
                    "title": sample["title"],
                    "query": sample["query"],
                    "difficulty_reason": sample["difficulty_reason"],
                    "target_section_hint": sample["target_section_hint"],
                    "gold_answer": sample["gold_answer"],
                    "method": method_name,
                    "extractor_model": EXTRACTOR_MODEL_NAME,
                    **result,
                }
            )
            new_rows.append(row)
            accumulated_rows.append(row)
            accumulated_rows.sort(key=lambda item: (item["page_id"], METHOD_ORDER.index(item["method"])))
            save_partial(accumulated_rows)
    return new_rows


def main() -> None:
    ensure_experiment_dirs()
    dataset = json.loads((PROCESSED_ROOT / "dataset.json").read_text(encoding="utf-8"))
    existing_rows = load_existing_rows()
    existing_keys = {row_key(row) for row in existing_rows}
    rows = existing_rows[:]

    tasks_by_method: Dict[str, List[Tuple[Dict[str, Any], Dict[str, Any], str]]] = {name: [] for name in METHOD_ORDER}
    for sample in dataset:
        page = json.loads((PROCESSED_ROOT / f"{sample['page_id']}.json").read_text(encoding="utf-8"))
        for method_name in METHOD_ORDER:
            key = (sample["page_id"], method_name)
            if key in existing_keys:
                continue
            tasks_by_method[method_name].append((sample, page, method_name))

    worker_map = {
        "direct_outline": 8,
        "keyword_chunk": 8,
        "recursive_dom": 3,
    }

    for method_name in METHOD_ORDER:
        tasks = tasks_by_method[method_name]
        if not tasks:
            print(f"[skip] {method_name} already complete")
            continue
        print(f"[start] {method_name}: {len(tasks)} tasks")
        build_rows_for_tasks(tasks, max_workers=worker_map[method_name], accumulated_rows=rows)

    summary_rows = summarize(rows)
    results_path = RESULTS_ROOT / "experiment_results.json"
    results_path.write_text(
        json.dumps({"summary": summary_rows, "rows": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    report_path = RESULTS_ROOT / "report_zh.md"
    report_path.write_text(build_report(rows, summary_rows, dataset_size=len(dataset)), encoding="utf-8")
    print(f"Saved results to {results_path}")
    print(f"Saved report to {report_path}")


if __name__ == "__main__":
    main()
