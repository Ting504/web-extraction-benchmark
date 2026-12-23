"""Build or verify the frozen government news list benchmark."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import time
from urllib.parse import urljoin, urlsplit

from bs4 import BeautifulSoup
from jsonschema import Draft202012Validator
import requests

ROOT = Path(__file__).resolve().parent / "dataset_simple_gov"
SITES = {
    "stats": ("国家统计局", "数据发布",
        "https://www.stats.gov.cn/sj/zxfb/index_{page}.html", ".list-content li a.pc_1600"),
    "ndrc": ("国家发展改革委", "新闻发布",
        "https://www.ndrc.gov.cn/xwdt/xwfb/index_{page}.html", "ul.u-list li a"),
    "mee": ("生态环境部", "新闻发布",
        "https://www.mee.gov.cn/ywdt/xwfb/index_{page}.shtml", "ul.cjcx_danduimg_list li dt a.cjcx_biaobnan"),
    "mem": ("应急管理部", "工作动态",
        "https://www.mem.gov.cn/xw/yjglbgzdt/index_{page}.shtml", ".tonglan_list .cont li a"),
    "mof": ("财政部", "财政新闻",
        "https://www.mof.gov.cn/zhengwuxinxi/caizhengxinwen/index_{page}.htm", "ul.xwfb_listbox li a"),
    "most": ("科技部", "科技部工作",
        "https://www.most.gov.cn/kjbgz/index_{page}.html", "ul.info_list2 li a"),
    "shaanxi": ("陕西省人民政府", "要闻",
        "https://www.shaanxi.gov.cn/xw/sxyw/index_{page}.html", "ul.szf_news-list li a"),
    "shanxi": ("山西省人民政府", "山西要闻",
        "https://www.shanxi.gov.cn/ywdt/sxyw/index_{page}.shtml", "ul.common-textnews-list li a"),
    "cq": ("重庆市人民政府", "今日重庆",
        "https://www.cq.gov.cn/ywdt/jrcq/index_{page}.html", ".common-list li a"),
    "wuhan": ("武汉市人民政府", "武汉动态",
        "https://www.wuhan.gov.cn/sy/whyw/index_{page}.shtml", ".articleList li a"),
}
SCHEMA = {"type": "object", "properties": {"items": {
    "type": "array", "items": {"type": "string"}}}, "required": ["items"]}


def clean(text):
    return " ".join(text.split())


def snapshot(content):
    # Some footer links carry an unrelated session identifier.
    text = content.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n").replace("\u200b", "")
    return re.sub(r";jsessionid=[\w.-]+", "", text, flags=re.I).encode("utf-8")


def make_sample(site, page, html):
    agency, section, template, selector = SITES[site]
    url = template.format(page=page)
    soup = BeautifulSoup(html.decode("utf-8"), "html.parser")
    nodes = soup.select(selector)
    if len(nodes) < 5 or not soup.title:
        raise ValueError("missing list")
    titles, links = [], []
    for node in nodes[:5]:
        if site == "mem":
            for date in node.select("span"):
                date.decompose()
        title = clean(node.get_text())
        link = urljoin(url, node["href"])
        if (len(title) < 5 or title.endswith(("...", "…")) or
                re.search(r"\d{4}[-/]\d{2}[-/]\d{2}$", title) or
                urlsplit(link).scheme not in {"http", "https"}):
            raise ValueError(f"invalid headline: {title}")
        if node.get("title") and clean(node["title"]) != title:
            raise ValueError(f"link text differs from tooltip: {title}")
        titles.append(title)
        links.append(link)
    if len(set(titles)) != 5 or len(set(links)) != 5:
        raise ValueError("duplicate item")
    return {
        "page_id": f"gov_{site}_{page:02}", "source": site, "agency": agency,
        "section": section, "page_index": page, "url": url,
        "title": clean(soup.title.get_text()), "selector": selector,
        "html_sha256": sha256(html).hexdigest(),
        "query": (f"请按页面顺序提取{agency}“{section}”栏目当前页主列表的前五条标题原文。"
                  "不要包含导航、序号、发布日期、摘要、网址或同一条目的重复展示。"
                  "只在 items 数组中返回五个标题字符串。"),
        "answer_schema": SCHEMA, "gold_answer": {"items": titles},
        "evidence_urls": links,
    }


def collect(site, root):
    rows = []
    seen = set()
    start, stop = (7, 20) if site == "mof" else (12, 36)
    if site == "ndrc":
        start = 13  # Revision 2 replaces index_12 with the next eligible page.
    with requests.Session() as session:
        for page in range(start, stop):
            path = root / "raw_html" / f"gov_{site}_{page:02}.html"
            url = SITES[site][2].format(page=page)
            try:
                if path.exists():
                    html = path.read_bytes()
                else:
                    time.sleep(1.5)
                    response = session.get(url, timeout=20, allow_redirects=False)
                    if response.status_code in (403, 429):
                        raise RuntimeError(f"Access restricted: {url}")
                    if response.status_code != 200:
                        raise ValueError(f"HTTP {response.status_code}")
                    html = snapshot(response.content)
                sample = make_sample(site, page, html)
                if seen.intersection(sample["evidence_urls"]):
                    raise ValueError("repeated article across pages")
            except (requests.RequestException, ValueError) as exc:
                print(site, page, exc, flush=True)
                continue
            if not path.exists():
                path.write_bytes(html)
            seen.update(sample["evidence_urls"])
            rows.append(sample)
            if len(rows) == 10:
                print(site, "10 pages", flush=True)
                return rows
    raise RuntimeError(f"{site}: only {len(rows)} usable pages")


def verify(root, samples):
    paths = {p.stem for p in (root / "raw_html").glob("*.html")}
    if len(samples) != 100 or paths != {s["page_id"] for s in samples}:
        raise ValueError("expected 100 samples with matching snapshots")
    for key in ("page_id", "url", "html_sha256", "gold_answer"):
        if len({json.dumps(s[key]) for s in samples}) != 100:
            raise ValueError(f"duplicate {key}")
    for site in SITES:
        if sum(s["source"] == site for s in samples) != 10:
            raise ValueError(f"{site}: expected 10 pages")
    if len({url for s in samples for url in s["evidence_urls"]}) != 500:
        raise ValueError("expected 500 distinct article links")
    for s in samples:
        html = (root / "raw_html" / (s["page_id"] + ".html")).read_bytes()
        if snapshot(html) != html or make_sample(s["source"], s["page_index"], html) != s:
            raise ValueError(f"snapshot mismatch: {s['page_id']}")
        Draft202012Validator(s["answer_schema"]).validate(s["gold_answer"])
    print("Verified 100 pages, 10 government sites, 500 headlines.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", type=Path, help="Fetch into a new directory; default: verify offline")
    args = parser.parse_args()
    root = args.collect or ROOT
    output = root / "processed/dataset.json"
    if args.collect:
        if output.exists():
            raise SystemExit("Refusing to overwrite a frozen dataset")
        (root / "raw_html").mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=5) as pool:
            samples = [s for group in pool.map(lambda site: collect(site, root), SITES) for s in group]
        verify(root, samples)
        output.parent.mkdir(exist_ok=True)
        output.write_text(json.dumps(samples, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    else:
        verify(root, json.loads(output.read_bytes()))
