from __future__ import annotations

import json
import os
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import requests
from bs4 import BeautifulSoup, NavigableString, Tag
from openai import OpenAI

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from base.base import LLMClient

EXPERIMENTS_ROOT = Path(__file__).resolve().parent
DATA_ROOT = EXPERIMENTS_ROOT / "dataset"
RAW_HTML_ROOT = DATA_ROOT / "raw_html"
PROCESSED_ROOT = DATA_ROOT / "processed"
RESULTS_ROOT = EXPERIMENTS_ROOT / "runs"

GENERATOR_MODEL_NAME = "qwen/qwen3.6-27b"
GENERATOR_BASE_URL = "https://wcode.net/api/gpt/v1"

EXTRACTOR_MODEL_NAME = "qwen3.5-35b-a3b"
EXTRACTOR_BASE_URL = "https://wcode.net/api/gpt/v1"

CANDIDATE_URLS: List[str] = [
    "https://docs.python.org/3/tutorial/datastructures.html",
    "https://developer.mozilla.org/en-US/docs/Web/HTTP/Caching",
    "https://docs.python.org/3/library/asyncio-task.html",
    "https://kubernetes.io/docs/concepts/services-networking/service/",
    "https://www.postgresql.org/docs/current/sql-select.html",
]


def ensure_experiment_dirs() -> None:
    for path in (DATA_ROOT, RAW_HTML_ROOT, PROCESSED_ROOT, RESULTS_ROOT):
        path.mkdir(parents=True, exist_ok=True)


def build_extractor_llm(model_name: str = EXTRACTOR_MODEL_NAME) -> LLMClient:
    client = LLMClient(
        api_key=os.environ.get("WCODE_API_KEY"),
        model_name=model_name,
        url=EXTRACTOR_BASE_URL,
    )
    client.time_out = 240.0
    return client


def build_generator_client() -> OpenAI:
    return OpenAI(
        api_key=os.environ["WCODE_API_KEY"],
        base_url=GENERATOR_BASE_URL,
    )


def generator_invoke_json(
    client: OpenAI,
    system_prompt: str,
    user_prompt: str,
    max_retries: int = 4,
) -> Any:
    last_error: Optional[str] = None
    for attempt in range(1, max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=GENERATOR_MODEL_NAME,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.2,
                timeout=1800,
            )
            text = (response.choices[0].message.content or "").strip()
            return json.loads(extract_json_text(text))
        except Exception as exc:
            last_error = str(exc)
            if attempt < max_retries:
                time.sleep(2 * attempt)
                continue
            raise RuntimeError(f"generator_invoke_json failed: {last_error}") from exc
    raise RuntimeError(f"generator_invoke_json failed: {last_error}")


def extractor_invoke_json(
    llm_client: LLMClient,
    system_prompt: str,
    user_prompt: str,
    max_retries: int = 3,
) -> Any:
    last_error: Optional[str] = None
    for attempt in range(1, max_retries + 1):
        try:
            text = llm_client.invoke(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=0.1,
            )
            return json.loads(extract_json_text(text))
        except Exception as exc:
            last_error = str(exc)
            if attempt < max_retries:
                time.sleep(attempt)
                continue
            raise RuntimeError(f"extractor_invoke_json failed: {last_error}") from exc
    raise RuntimeError(f"extractor_invoke_json failed: {last_error}")


def fetch_html(url: str, timeout: int = 40) -> Tuple[str, str]:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/136.0.0.0 Safari/537.36"
        )
    }
    response = requests.get(url, headers=headers, timeout=timeout)
    response.raise_for_status()
    response.encoding = response.encoding or response.apparent_encoding or "utf-8"
    return response.url, response.text


def normalize_text(text: str) -> str:
    if not text:
        return ""
    normalized = (
        text.replace("\xa0", " ")
        .replace("\u200b", "")
        .replace("\ufeff", "")
        .replace("\r", "\n")
    )
    normalized = re.sub(r"[ \t]+", " ", normalized)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def slugify_url(url: str) -> str:
    slug = re.sub(r"^https?://", "", url)
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", slug).strip("_")
    return slug[:120] or "page"


def clean_noise_from_soup(soup: BeautifulSoup) -> BeautifulSoup:
    for tag in soup.find_all(
        [
            "script",
            "style",
            "noscript",
            "svg",
            "iframe",
            "canvas",
            "form",
            "button",
        ]
    ):
        tag.decompose()
    return soup


def tag_text_len(tag: Tag) -> int:
    return len(normalize_text(tag.get_text(" ", strip=True)))


def choose_main_container(soup: BeautifulSoup) -> Tag:
    selectors = [
        "main",
        "article",
        "[role=main]",
        "#content",
        "#main-content",
        "#main",
        ".main-content",
        ".article-content",
        ".content",
        ".documentation",
        ".theme-doc-markdown",
        ".md-content",
    ]
    candidates: List[Tag] = []
    for selector in selectors:
        candidates.extend(soup.select(selector))

    candidates = [tag for tag in candidates if isinstance(tag, Tag)]
    if candidates:
        candidates.sort(key=tag_text_len, reverse=True)
        if tag_text_len(candidates[0]) > 500:
            return candidates[0]

    body = soup.body or soup
    scored: List[Tuple[float, Tag]] = []
    for tag in body.find_all(["div", "section", "article", "main"], recursive=True):
        text = normalize_text(tag.get_text(" ", strip=True))
        if len(text) < 500:
            continue
        link_text = sum(
            len(normalize_text(link.get_text(" ", strip=True)))
            for link in tag.find_all("a")
        )
        header_penalty = 0
        for ancestor in tag.parents:
            if not isinstance(ancestor, Tag):
                continue
            if ancestor.name in {"header", "footer", "nav", "aside"}:
                header_penalty += 500
        score = len(text) - 0.45 * link_text - header_penalty
        scored.append((score, tag))

    if scored:
        scored.sort(key=lambda item: item[0], reverse=True)
        return scored[0][1]
    return body


def extract_main_content_html(html: str) -> str:
    soup = clean_noise_from_soup(BeautifulSoup(html, "html.parser"))
    root = choose_main_container(soup)
    return str(root)


def html_to_outline_text(html: str, max_chars: Optional[int] = None) -> str:
    soup = clean_noise_from_soup(BeautifulSoup(html, "html.parser"))
    root = choose_main_container(soup)
    lines: List[str] = []
    seen: set[str] = set()
    block_tags = {
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "p",
        "li",
        "dt",
        "dd",
        "pre",
        "code",
        "blockquote",
        "tr",
        "th",
        "td",
    }

    for elem in root.find_all(block_tags):
        if any(parent.name in {"pre", "code"} for parent in elem.parents if isinstance(parent, Tag)) and elem.name == "code":
            continue
        text = normalize_text(elem.get_text(" ", strip=True))
        if not text:
            continue
        if elem.name.startswith("h"):
            level = int(elem.name[1])
            line = f"{'#' * level} {text}"
        elif elem.name == "li":
            line = f"- {text}"
        elif elem.name == "tr":
            cells = [normalize_text(cell.get_text(" ", strip=True)) for cell in elem.find_all(["th", "td"])]
            cells = [cell for cell in cells if cell]
            if not cells:
                continue
            line = " | ".join(cells)
        elif elem.name in {"pre", "code"}:
            line = f"`{text}`"
        else:
            line = text
        if line in seen:
            continue
        seen.add(line)
        lines.append(line)

    outline = "\n".join(lines)
    if max_chars is not None:
        return outline[:max_chars]
    return outline


def extract_visible_text(html: str, max_chars: Optional[int] = None) -> str:
    soup = clean_noise_from_soup(BeautifulSoup(html, "html.parser"))
    text = normalize_text(soup.get_text("\n", strip=True))
    if max_chars is not None:
        return text[:max_chars]
    return text


def extract_json_text(text: str) -> str:
    text = text.strip()
    code_match = re.search(r"```json\s*(.*?)\s*```", text, re.DOTALL)
    if code_match:
        text = code_match.group(1).strip()
    else:
        code_match = re.search(r"```\s*(.*?)\s*```", text, re.DOTALL)
        if code_match:
            text = code_match.group(1).strip()

    for opening_char, closing_char in (("{", "}"), ("[", "]")):
        fragment = extract_balanced_fragment(text, opening_char, closing_char)
        if fragment is not None:
            return fragment
    return text


def extract_balanced_fragment(text: str, opening_char: str, closing_char: str) -> Optional[str]:
    for start_index, char in enumerate(text):
        if char != opening_char:
            continue
        depth = 0
        in_string = False
        escape = False
        for current_index in range(start_index, len(text)):
            current_char = text[current_index]
            if in_string:
                if escape:
                    escape = False
                elif current_char == "\\":
                    escape = True
                elif current_char == '"':
                    in_string = False
                continue
            if current_char == '"':
                in_string = True
                continue
            if current_char == opening_char:
                depth += 1
            elif current_char == closing_char:
                depth -= 1
                if depth == 0:
                    return text[start_index : current_index + 1]
    return None


def tokenize_for_overlap(text: str) -> List[str]:
    tokens = re.findall(r"[\u4e00-\u9fff]{1,4}|[A-Za-z0-9_./+-]+", text.lower())
    return tokens


def keyword_score(query: str, chunk: str) -> float:
    query_counter = Counter(tokenize_for_overlap(query))
    chunk_counter = Counter(tokenize_for_overlap(chunk))
    if not query_counter or not chunk_counter:
        return 0.0
    overlap = 0.0
    for token, count in query_counter.items():
        overlap += min(count, chunk_counter.get(token, 0))
    bonus = 0.0
    if any(marker in chunk for marker in ("#", "-", "|")):
        bonus += 0.15
    return overlap + bonus


def split_text_into_chunks(text: str, max_chars: int = 1600, overlap: int = 240) -> List[str]:
    paragraphs = [part.strip() for part in text.split("\n") if part.strip()]
    chunks: List[str] = []
    current: List[str] = []
    current_len = 0

    for para in paragraphs:
        para_len = len(para) + 1
        if current and current_len + para_len > max_chars:
            chunk = "\n".join(current).strip()
            if chunk:
                chunks.append(chunk)
            if overlap > 0:
                tail = chunk[-overlap:]
                current = [tail, para]
                current_len = len(tail) + len(para) + 1
            else:
                current = [para]
                current_len = len(para)
        else:
            current.append(para)
            current_len += para_len

    if current:
        chunk = "\n".join(current).strip()
        if chunk:
            chunks.append(chunk)
    return chunks


def normalize_scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    return normalize_text(str(value)).lower()


def canonical_item(value: Any) -> str:
    if isinstance(value, dict):
        normalized_dict = {key: canonical_item(val) for key, val in sorted(value.items())}
        return json.dumps(normalized_dict, ensure_ascii=False, sort_keys=True)
    if isinstance(value, list):
        normalized_list = sorted(canonical_item(item) for item in value)
        return json.dumps(normalized_list, ensure_ascii=False)
    return normalize_scalar(value)


def canonical_answer(value: Any) -> str:
    return canonical_item(value)


def extract_items_for_eval(answer: Any) -> List[str]:
    if not isinstance(answer, dict):
        return [canonical_item(answer)]
    items = answer.get("items")
    if not isinstance(items, list):
        return [canonical_item(answer)]
    return [canonical_item(item) for item in items]


def compute_metrics(gold_answer: Any, pred_answer: Any) -> Dict[str, float]:
    gold_items = Counter(extract_items_for_eval(gold_answer))
    pred_items = Counter(extract_items_for_eval(pred_answer))
    overlap = sum((gold_items & pred_items).values())
    gold_total = sum(gold_items.values())
    pred_total = sum(pred_items.values())

    precision = overlap / pred_total if pred_total else 0.0
    recall = overlap / gold_total if gold_total else 0.0
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    exact_match = 1.0 if canonical_answer(gold_answer) == canonical_answer(pred_answer) else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "exact_match": exact_match,
    }


@dataclass
class DOMNode:
    tag_name: str
    text: str
    html: str
    children: List["DOMNode"] = field(default_factory=list)

    def is_leaf(self) -> bool:
        return not self.children


def build_dom_tree(element: Any, max_compact_chars: int = 900) -> Optional[DOMNode]:
    ignore_tags = {"script", "style", "noscript", "iframe", "svg", "canvas"}
    if isinstance(element, NavigableString):
        text = normalize_text(str(element))
        if not text:
            return None
        return DOMNode(tag_name="#text", text=text, html=text)

    if not isinstance(element, Tag):
        return None
    if element.name in ignore_tags:
        return None

    compact_text = normalize_text(element.get_text(" ", strip=True))
    if not compact_text:
        return None
    if len(compact_text) <= max_compact_chars:
        return DOMNode(tag_name=element.name, text=compact_text, html=str(element))

    children: List[DOMNode] = []
    for child in element.children:
        node = build_dom_tree(child, max_compact_chars=max_compact_chars)
        if node is not None:
            children.append(node)

    if not children:
        return DOMNode(tag_name=element.name, text=compact_text, html=str(element))

    merged_text = normalize_text(" ".join(child.text for child in children if child.text))
    return DOMNode(tag_name=element.name, text=merged_text or compact_text, html=str(element), children=children)


def expand_frontier_once(frontier: Sequence[DOMNode]) -> Tuple[List[DOMNode], bool]:
    expanded: List[DOMNode] = []
    expandable = False
    for node in frontier:
        if node.children:
            expandable = True
            expanded.extend(node.children)
        else:
            expanded.append(node)
    return expanded, expandable


def build_dynamic_frontier(
    current_node: DOMNode,
    min_candidates: int = 6,
    max_candidates: int = 18,
    max_depth: int = 4,
) -> List[DOMNode]:
    if not current_node.children:
        return []
    frontier: List[DOMNode] = [current_node]
    best_frontier: List[DOMNode] = current_node.children[:]

    for _ in range(max_depth):
        previous_frontier = frontier[:]
        frontier, expandable = expand_frontier_once(frontier)
        non_empty = [node for node in frontier if node.text]
        if not non_empty:
            continue
        best_frontier = non_empty
        if min_candidates <= len(non_empty) <= max_candidates:
            return non_empty
        if len(non_empty) > max_candidates and previous_frontier:
            prev_non_empty = [node for node in previous_frontier if node.text]
            if prev_non_empty:
                return prev_non_empty
        if not expandable:
            break
    return best_frontier


RECURSIVE_SELECT_SYSTEM_PROMPT = """你是一个网页节点筛选助手。

你会看到：
1. 用户抽取需求
2. 页面的大致结构摘要
3. 一组候选节点，每个节点都来自同一个长网页的不同局部

你的任务：
- 判断哪些节点最可能包含回答用户需求所必需的信息
- 只输出 JSON：{"selected_ids":[数字列表]}
- 如果都不相关，输出 {"selected_ids":[]}

规则：
- 只选当前真正需要继续深入或保留的节点
- 不要猜测不存在的节点编号
- 当需求明确限定某个章节、某类条目、某组参数时，必须优先选择标题和内容都匹配的节点
- 宁可少选也不要大面积误选
- 如果你认为多个节点都可能贡献答案，可以同时选择多个
"""


FINAL_EXTRACT_SYSTEM_PROMPT = """你是一个严格的网页信息抽取助手。

输入会包含：
1. 用户查询
2. 目标 JSON Schema
3. 若干来自网页的证据片段

要求：
- 只能根据给定证据抽取
- 输出必须是合法 JSON
- 不要附加解释
- 如果缺失信息，尽量保守，不要编造
- 输出值必须保持原文语言，不要把英文翻译成中文，也不要把中文翻译成英文
- 如果页面原文中出现的是函数名、方法名、签名、常量名、选项名、表格单元格内容，必须尽量逐字复制，保留括号、星号、逗号、大小写和特殊符号
- 如果原文是 `median()`，不要输出 `median`
- 如果原文是 `\"controller\"` 或 `\"staff\" or \"cluster-admins\"`，不要自行去掉引号或改写措辞
- 描述类字段优先抽取与答案直接对应的原文片段，不要总结、解释、扩写或意译
- 如果只能找到更长的原文描述，也应尽量保持原文措辞，不要用自己的话改写
"""


def recursive_dom_extract(
    llm_client: LLMClient,
    query: str,
    answer_schema: Dict[str, Any],
    page_outline: str,
    page_html: str,
    max_selected_fragments: int = 8,
    max_iterations: int = 6,
) -> Dict[str, Any]:
    soup = clean_noise_from_soup(BeautifulSoup(page_html, "html.parser"))
    root_tag = choose_main_container(soup)
    root_node = build_dom_tree(root_tag)
    if root_node is None:
        raise RuntimeError("Failed to build DOM tree for recursive extraction.")

    stack: List[DOMNode] = [root_node]
    selected_fragments: List[str] = []

    iterations = 0
    while stack and len(selected_fragments) < max_selected_fragments and iterations < max_iterations:
        iterations += 1
        current = stack.pop()
        frontier = build_dynamic_frontier(current)
        if not frontier:
            if current.text:
                selected_fragments.append(current.text)
            continue

        candidates: Dict[int, DOMNode] = {}
        prompt_parts = [
            f"用户查询：{query}",
            f"页面大致结构：\n{page_outline[:5000]}",
            "候选节点如下：",
        ]
        for idx, node in enumerate(frontier, start=1):
            snippet = node.text[:1200]
            candidates[idx] = node
            prompt_parts.append(f"[节点 {idx}]\n{snippet}")

        selected_ids: List[int] = []
        try:
            selection = extractor_invoke_json(
                llm_client=llm_client,
                system_prompt=RECURSIVE_SELECT_SYSTEM_PROMPT,
                user_prompt="\n\n".join(prompt_parts),
            )
            raw_ids = selection.get("selected_ids", [])
            if isinstance(raw_ids, list):
                for raw_id in raw_ids:
                    if isinstance(raw_id, int) and raw_id in candidates:
                        selected_ids.append(raw_id)
        except Exception:
            selected_ids = []

        if not selected_ids:
            scored_frontier = sorted(
                ((keyword_score(query, node.text[:1600]), idx) for idx, node in candidates.items()),
                key=lambda item: item[0],
                reverse=True,
            )
            if scored_frontier:
                best_score, best_idx = scored_frontier[0]
                if best_score > 0:
                    selected_ids = [best_idx]

        for selected_id in selected_ids:
            node = candidates[selected_id]
            if node.is_leaf() or len(node.text) <= 600:
                selected_fragments.append(node.text)
            else:
                stack.append(node)

    evidence_text = "\n\n---\n".join(selected_fragments[:max_selected_fragments])
    return extractor_invoke_json(
        llm_client=llm_client,
        system_prompt=FINAL_EXTRACT_SYSTEM_PROMPT,
        user_prompt=(
            f"用户查询：{query}\n\n"
            f"目标 JSON Schema：\n{json.dumps(answer_schema, ensure_ascii=False, indent=2)}\n\n"
            f"网页证据：\n{evidence_text}"
        ),
    )


def direct_outline_extract(
    llm_client: LLMClient,
    query: str,
    answer_schema: Dict[str, Any],
    outline_text: str,
) -> Dict[str, Any]:
    return extractor_invoke_json(
        llm_client=llm_client,
        system_prompt=FINAL_EXTRACT_SYSTEM_PROMPT,
        user_prompt=(
            f"用户查询：{query}\n\n"
            f"目标 JSON Schema：\n{json.dumps(answer_schema, ensure_ascii=False, indent=2)}\n\n"
            f"网页全文提纲：\n{outline_text[:12000]}"
        ),
    )


def keyword_chunk_extract(
    llm_client: LLMClient,
    query: str,
    answer_schema: Dict[str, Any],
    outline_text: str,
    top_k: int = 4,
) -> Dict[str, Any]:
    chunks = split_text_into_chunks(outline_text, max_chars=1500, overlap=180)
    ranked = sorted(
        ((keyword_score(query, chunk), idx, chunk) for idx, chunk in enumerate(chunks)),
        key=lambda item: item[0],
        reverse=True,
    )
    selected = [chunk for score, _, chunk in ranked[:top_k] if score > 0]
    if not selected:
        selected = [outline_text[:4000]]
    context = "\n\n=====\n\n".join(
        f"[Chunk {idx + 1}]\n{chunk}" for idx, chunk in enumerate(selected)
    )
    return extractor_invoke_json(
        llm_client=llm_client,
        system_prompt=FINAL_EXTRACT_SYSTEM_PROMPT,
        user_prompt=(
            f"用户查询：{query}\n\n"
            f"目标 JSON Schema：\n{json.dumps(answer_schema, ensure_ascii=False, indent=2)}\n\n"
            f"候选文本块：\n{context}"
        ),
    )


def average_metric(rows: Iterable[Dict[str, Any]], metric_name: str) -> float:
    values = [float(row[metric_name]) for row in rows]
    if not values:
        return 0.0
    return sum(values) / len(values)
