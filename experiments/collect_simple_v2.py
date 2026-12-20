"""Freeze 50 catalogue pages and 50 daily news pages for the new Simple set."""
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
import json
from pathlib import Path
import time

import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent / "dataset_simple_v2"
RAW = ROOT / "raw_html"


def collect(source):
    session = requests.Session()
    samples = []
    for i in range(50):
        books = source == "books"
        day = date(2026, 5, 1) + timedelta(days=i)
        url = (f"https://books.toscrape.com/catalogue/page-{i+1}.html" if books else
               f"https://news.ycombinator.com/front?day={day}")
        selector = "article.product_pod .price_color" if books else "tr.athing .titleline > a"
        page_id = f"{source}_{i+1:02}"
        path = RAW / (page_id + ".html")
        for attempt in range(4):
            try:
                if path.exists():
                    html = path.read_text()
                else:
                    time.sleep(1 + 2 * attempt)
                    response = session.get(url, timeout=30)
                    response.raise_for_status()
                    html = response.content.decode("utf-8")
                soup = BeautifulSoup(html, "html.parser")
                values = [node.get_text(" ", strip=True) for node in soup.select(selector)]
                if len(values) < 5 or not all(values[:5]):
                    raise ValueError("Incomplete list")
                if not path.exists():
                    path.write_text(html)
                break
            except (requests.RequestException, ValueError):
                if attempt == 3:
                    raise
        samples.append(dict(
            page_id=page_id, source=source, url=url, selector=selector,
            query=("按页面顺序提取商品列表前五本书的价格，保留英镑符号和两位小数。只返回五个价格字符串。"
                   if books else "按页面顺序提取新闻列表前五条新闻的标题原文，排除序号、网址、来源域名和积分。只返回五个标题字符串。"),
            answer_schema={"type":"object", "properties":{"items":{"type":"array", "items":{"type":"string"}}},
                           "required":["items"]},
            gold_answer={"items":values[:5]},
        ))
        if (i + 1) % 10 == 0:
            print(source, i + 1, flush=True)
    return samples


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=2) as executor:
        data = sum(executor.map(collect, ["books", "news"]), [])
    assert len({tuple(s["gold_answer"]["items"]) for s in data}) == 100
    output = ROOT / "processed/dataset.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(data, indent=2, ensure_ascii=False))
