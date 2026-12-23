"""Run from the project root with python -m experiments.benchmark_oss."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from contextlib import redirect_stdout
from functools import partial

import jsonschema
import requests

ROOT = Path(__file__).resolve().parent
# Import the distribution before adding experiments/ (it contains a crawl4ai shim).
if "crawl4ai" in sys.argv:
    import crawl4ai as c4
    if ROOT in Path(c4.__file__).resolve().parents:
        raise ImportError("Use python -m experiments.benchmark_oss with Crawl4AI installed")

sys.path.insert(0, str(ROOT))
from experiment_lib import EXTRACTOR_BASE_URL, EXTRACTOR_MODEL_NAME, compute_metrics
from run_experiment import build_strict_query
from true_recursive_acquisition_runner import run_true_recursive_acquisition


def recursive_dom(sample, html, *, model_name=EXTRACTOR_MODEL_NAME):
    # Each recursive task runs in a separate process to isolate verbose output.
    with open(os.devnull, "w") as sink, redirect_stdout(sink):
        return run_true_recursive_acquisition(
            query=build_strict_query(sample["query"]), answer_schema=sample["answer_schema"],
            url=sample["url"], html=html, min_frontier_candidates=8,
            max_frontier_candidates=16, max_frontier_depth=3, max_node_str_num=380,
            llm_timeout=240.0, model_name=model_name,
        )


def crawl4ai(sample, html):
    url = sample["url"]
    scraped = c4.LXMLWebScrapingStrategy().scrap(url, html)
    if not scraped.success or not scraped.cleaned_html:
        raise ValueError("HTML parsing failed")
    markdown = c4.DefaultMarkdownGenerator().generate_markdown(
        scraped.cleaned_html, base_url=url, citations=False
    ).raw_markdown
    if not markdown.strip():
        raise ValueError("No Markdown")
    strategy = c4.LLMExtractionStrategy(
        llm_config=c4.LLMConfig(provider="openai/" + EXTRACTOR_MODEL_NAME,
                                api_token=os.environ["WCODE_API_KEY"], base_url=EXTRACTOR_BASE_URL),
        instruction=build_strict_query(sample["query"]) + "\nReturn a single block containing the items array.",
        schema=sample["answer_schema"], extraction_type="schema", apply_chunking=False,
        extra_args={"temperature": 0.1, "timeout": 240, "num_retries": 1},
    )
    blocks = strategy.run(url, [markdown])
    if not blocks or not strategy.usages:
        raise ValueError("No extracted blocks: " + str(blocks)[:200])
    items = []
    for block in blocks:
        if block.get("error"):
            raise ValueError(str(block.get("content"))[:200])
        if not isinstance(block.get("items"), list):
            raise ValueError("Missing items array: " + str(list(block))[:100])
        items.extend(block["items"])
    return {"items": items}


def firecrawl(sample, html):
    prompt = (build_strict_query(sample["query"]) +
              '\n只输出一个包含 items 数组的 JSON 对象，逐项遵循以下 JSON Schema，勿输出 Schema 本身。\n' +
              json.dumps(sample["answer_schema"], ensure_ascii=False))
    options = {"timeout": 240000, "formats": [{"type": "json", "schema": sample["answer_schema"],
                             "prompt": prompt}]}
    response = requests.post("http://127.0.0.1:33002/v2/parse",
                             files={"file": ("page.html", html.encode(), "text/html")},
                             data={"options": json.dumps(options)}, timeout=300)
    data = response.json()
    if not response.ok or not data.get("success"):
        raise ValueError(str(data.get("error", response.status_code))[:240])
    return data["data"]["json"]


def evaluate(method, dataset, sample):
    html = (dataset / "raw_html" / (sample["page_id"] + ".html")).read_text()
    row = {"page_id": sample["page_id"], "url": sample["url"],
           "html_sha256": hashlib.sha256(html.encode()).hexdigest(),
           "status": "error", "schema_valid": False, "prediction": None}
    try:
        prediction = method(sample, html)
        row["prediction"] = prediction
        if not isinstance(prediction, dict) or not isinstance(prediction.get("items"), list):
            raise ValueError("Invalid root")
        row["status"] = "ok"
        row["schema_valid"] = jsonschema.Draft202012Validator(sample["answer_schema"]).is_valid(prediction)
    except Exception as exc:
        row["error"] = re.sub(r"sk-[^\s'\"]+", "[redacted]", str(exc))[:240]
    row.update(compute_metrics(sample["gold_answer"], row["prediction"] or {"items": []}))
    return row


def main():
    p = argparse.ArgumentParser()
    methods = {"crawl4ai": crawl4ai, "firecrawl": firecrawl, "recursive_dom": recursive_dom}
    p.add_argument("method", choices=methods)
    p.add_argument("data", choices=["hard", "simple"])
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--model", help="Override recursive_dom model; store runs separately by model ID")
    args = p.parse_args()
    method = methods[args.method]
    if args.model is not None:
        if method != recursive_dom or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*(/[a-zA-Z0-9][a-zA-Z0-9._-]*)?", args.model):
            p.error("--model requires recursive_dom and a valid model ID")
    if method == crawl4ai:
        version = importlib.metadata.version("crawl4ai")
    elif method == firecrawl:
        version = os.environ["FIRECRAWL_VERSION"]
    else:
        version = hashlib.sha256((ROOT.parent / "web_info_extract/recursive_acquisition.py").read_bytes()).hexdigest()
    dataset = ROOT / ("dataset" if args.data == "hard" else "dataset_simple_gov")
    run_name = "simple_gov" if args.data == "simple" else "hard"
    raw = (dataset / "processed/dataset.json").read_bytes()
    samples = json.loads(raw)
    assert len(samples) == len({s["page_id"] for s in samples}) == 100
    out = ROOT / "runs/oss" / run_name / (args.method + ".json")
    if args.model:
        out = ROOT / "runs/model_comparison" / run_name / args.model / out.name
    out.parent.mkdir(parents=True, exist_ok=True)
    config = dict(method=args.method, version=version, model=args.model or EXTRACTOR_MODEL_NAME,
                  dataset_sha256=hashlib.sha256(raw).hexdigest())
    rows = {}
    if out.exists():
        previous = json.loads(out.read_text())
        if previous["config"] != config:
            raise ValueError("Dataset or method changed")
        rows = {r["page_id"]: r for r in previous["rows"]}
    tasks = [samples[0], samples[-1]] if args.pilot else samples
    pool = ProcessPoolExecutor if method == recursive_dom else ThreadPoolExecutor
    if args.model:
        method = partial(method, model_name=args.model)
    with pool(max_workers=args.workers) as executor:
        futures = [executor.submit(evaluate, method, dataset, s) for s in tasks if s["page_id"] not in rows]
        for future in as_completed(futures):
            row = future.result()
            rows[row["page_id"]] = row
            print(len(rows), row["page_id"], row["status"], row["schema_valid"],
                  round(row["f1"], 3), row.get("error", ""), flush=True)
            summary = {k: statistics.mean(r[k] for r in rows.values())
                       for k in ("schema_valid", "precision", "recall", "f1", "exact_match")}
            summary.update(n=len(rows), success_rate=statistics.mean(r["status"] == "ok" for r in rows.values()))
            tmp = out.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(config=config, summary=summary,
                                           rows=[rows[s["page_id"]] for s in samples if s["page_id"] in rows]),
                                      ensure_ascii=False, indent=2))
            tmp.replace(out)
            if len(rows) == args.workers and not summary["success_rate"]:
                for f in futures:
                    f.cancel()
                raise RuntimeError("All initial requests failed")


if __name__ == "__main__":
    main()
