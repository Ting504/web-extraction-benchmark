from __future__ import annotations

import json
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple
from urllib.parse import urldefrag, urljoin, urlparse

from bs4 import BeautifulSoup

from experiment_lib import (
    PROCESSED_ROOT,
    RAW_HTML_ROOT,
    ensure_experiment_dirs,
    extract_main_content_html,
    extract_visible_text,
    fetch_html,
    html_to_outline_text,
    normalize_text,
    slugify_url,
)


TARGET_PAGE_COUNT = 100
MIN_VISIBLE_TEXT_CHARS = 4200
MIN_OUTLINE_CHARS = 2400
MAX_FETCH_PER_SOURCE = 420
POLITE_SLEEP_SECONDS = 0.2

SEED_URLS = [
    "https://docs.python.org/3/tutorial/datastructures.html",
    "https://developer.mozilla.org/en-US/docs/Web/HTTP/Caching",
    "https://docs.python.org/3/library/asyncio-task.html",
    "https://kubernetes.io/docs/concepts/services-networking/service/",
    "https://www.postgresql.org/docs/current/sql-select.html",
]


@dataclass(frozen=True)
class CrawlSource:
    name: str
    seeds: Tuple[str, ...]
    allowed_domain: str
    allowed_prefixes: Tuple[str, ...]
    target_count: int


CRAWL_SOURCES: Tuple[CrawlSource, ...] = (
    CrawlSource(
        name="python_docs",
        seeds=(
            "https://docs.python.org/3/library/index.html",
            "https://docs.python.org/3/reference/index.html",
            "https://docs.python.org/3/tutorial/index.html",
            "https://docs.python.org/3/howto/index.html",
            "https://docs.python.org/3/contents.html",
        ),
        allowed_domain="docs.python.org",
        allowed_prefixes=("/3/library/", "/3/reference/", "/3/tutorial/", "/3/howto/"),
        target_count=95,
    ),
)


def canonicalize_url(url: str) -> str:
    clean, _ = urldefrag(url.strip())
    parsed = urlparse(clean)
    path = parsed.path or "/"
    if path != "/" and path.endswith("/"):
        path = path[:-1]
    normalized = parsed._replace(query="", fragment="", path=path)
    return normalized.geturl()


def is_allowed_url(url: str, source: CrawlSource) -> bool:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        return False
    if parsed.netloc != source.allowed_domain:
        return False
    if not any(parsed.path.startswith(prefix) for prefix in source.allowed_prefixes):
        return False
    if parsed.path.endswith((".pdf", ".zip", ".gz", ".svg", ".png", ".jpg", ".jpeg")):
        return False
    blocked_tokens = (
        "/_redirects",
        "/search",
        "/print",
        "/contributors.txt",
        "/feeds/",
        "/rss",
        "/releases.atom",
    )
    return not any(token in parsed.path for token in blocked_tokens)


def extract_allowed_links(html: str, base_url: str, source: CrawlSource) -> List[str]:
    soup = BeautifulSoup(html, "html.parser")
    discovered: List[str] = []
    seen: Set[str] = set()
    for tag in soup.find_all("a", href=True):
        href = tag.get("href", "").strip()
        if not href or href.startswith(("mailto:", "javascript:", "#")):
            continue
        absolute = canonicalize_url(urljoin(base_url, href))
        if absolute in seen:
            continue
        if is_allowed_url(absolute, source):
            seen.add(absolute)
            discovered.append(absolute)
    return discovered


def quality_score(outline_text: str, visible_text: str) -> float:
    heading_count = outline_text.count("\n#")
    bullet_count = outline_text.count("\n- ")
    table_count = outline_text.count(" | ")
    code_count = outline_text.count("`")
    return (
        len(visible_text)
        + 0.65 * len(outline_text)
        + 180 * heading_count
        + 60 * bullet_count
        + 90 * table_count
        + 35 * code_count
    )


def build_processed_page(final_url: str, html: str, source_name: str) -> Optional[dict]:
    main_html = extract_main_content_html(html)
    outline_text = html_to_outline_text(main_html)
    visible_text = extract_visible_text(main_html)
    if len(visible_text) < MIN_VISIBLE_TEXT_CHARS or len(outline_text) < MIN_OUTLINE_CHARS:
        return None

    soup = BeautifulSoup(html, "html.parser")
    title = ""
    if soup.title and soup.title.string:
        title = normalize_text(soup.title.string)

    page_id = slugify_url(final_url)
    raw_path = RAW_HTML_ROOT / f"{page_id}.html"
    raw_path.write_text(html, encoding="utf-8")

    processed = {
        "page_id": page_id,
        "url": final_url,
        "source": source_name,
        "title": title,
        "raw_html_path": raw_path.relative_to(RAW_HTML_ROOT.parent).as_posix(),
        "main_html": main_html,
        "outline_text": outline_text,
        "visible_text": visible_text,
        "raw_html_chars": len(html),
        "outline_chars": len(outline_text),
        "visible_text_chars": len(visible_text),
        "quality_score": quality_score(outline_text, visible_text),
    }
    processed_path = PROCESSED_ROOT / f"{page_id}.json"
    processed_path.write_text(json.dumps(processed, ensure_ascii=False, indent=2), encoding="utf-8")
    return processed


def crawl_source(source: CrawlSource, known_urls: Set[str]) -> List[dict]:
    queue = deque(canonicalize_url(url) for url in source.seeds)
    visited: Set[str] = set()
    accepted: List[dict] = []

    while queue and len(accepted) < source.target_count and len(visited) < MAX_FETCH_PER_SOURCE:
        url = queue.popleft()
        if url in visited or url in known_urls:
            continue
        visited.add(url)
        try:
            final_url, html = fetch_html(url, timeout=45)
        except Exception as exc:
            print(f"[crawl:{source.name}] skip {url} ({exc})")
            continue

        final_url = canonicalize_url(final_url)
        if final_url in known_urls or not is_allowed_url(final_url, source):
            continue

        processed = build_processed_page(final_url, html, source.name)
        if processed is not None:
            accepted.append(processed)
            known_urls.add(final_url)
            print(
                f"[crawl:{source.name}] accepted {len(accepted)}/{source.target_count}: "
                f"{processed['page_id']} chars={processed['visible_text_chars']}"
            )

        for link in extract_allowed_links(html, final_url, source):
            if link not in visited and link not in known_urls:
                queue.append(link)

        time.sleep(POLITE_SLEEP_SECONDS)

    return accepted


def save_processed_pages(processed_pages: Iterable[dict]) -> None:
    manifest = []
    for processed in processed_pages:
        processed_path = PROCESSED_ROOT / f"{processed['page_id']}.json"
        manifest.append(
            {
                "page_id": processed["page_id"],
                "url": processed["url"],
                "source": processed["source"],
                "title": processed["title"],
                "processed_path": processed_path.relative_to(PROCESSED_ROOT.parent).as_posix(),
                "raw_html_chars": processed["raw_html_chars"],
                "outline_chars": processed["outline_chars"],
                "visible_text_chars": processed["visible_text_chars"],
                "quality_score": processed["quality_score"],
            }
        )

    manifest.sort(key=lambda item: (-item["quality_score"], item["page_id"]))
    manifest = manifest[:TARGET_PAGE_COUNT]
    manifest_path = Path(PROCESSED_ROOT / "pages_manifest.json")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    source_summary: Dict[str, int] = {}
    for item in manifest:
        source_summary[item["source"]] = source_summary.get(item["source"], 0) + 1
    (PROCESSED_ROOT / "source_summary.json").write_text(
        json.dumps(source_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Saved {len(manifest)} pages to {manifest_path}")
    print(json.dumps(source_summary, ensure_ascii=False, indent=2))


def main() -> None:
    ensure_experiment_dirs()
    if any(RAW_HTML_ROOT.iterdir()) or any(PROCESSED_ROOT.iterdir()):
        raise SystemExit("Use an empty dataset directory in a separate copy to fetch pages.")

    processed_pages: List[dict] = []
    known_urls: Set[str] = set()

    for index, url in enumerate(SEED_URLS, start=1):
        final_url, html = fetch_html(url, timeout=45)
        final_url = canonicalize_url(final_url)
        processed = build_processed_page(final_url, html, source_name="seed")
        if processed is None:
            raise RuntimeError(f"Seed page too short after cleaning: {url}")
        processed_pages.append(processed)
        known_urls.add(final_url)
        print(f"[seed {index}/{len(SEED_URLS)}] kept {processed['page_id']}")

    for source in CRAWL_SOURCES:
        crawled = crawl_source(source, known_urls)
        processed_pages.extend(crawled)

    if len(processed_pages) < TARGET_PAGE_COUNT:
        raise RuntimeError(
            f"Only collected {len(processed_pages)} pages, below target {TARGET_PAGE_COUNT}"
        )

    save_processed_pages(processed_pages)


if __name__ == "__main__":
    main()
