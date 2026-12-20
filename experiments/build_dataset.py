import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from experiment_lib import (
    PROCESSED_ROOT,
    build_generator_client,
    ensure_experiment_dirs,
    generator_invoke_json,
)


DATASET_SYSTEM_PROMPT = """你是一个长网页信息抽取数据集构建助手。

你会得到一个长网页的标题、URL 以及若干候选章节片段。请只基于这些真实片段，构造一个“困难但可验证”的抽取样本。

输出必须是 JSON，对应结构：
{
  "query": "用户抽取问题，中文描述",
  "difficulty_reason": "为什么这个任务在长网页中较难",
  "answer_schema": {
    "type": "object",
    "properties": {
      "items": {
        "type": "array",
        "items": {
          "type": "object 或 string"
        }
      }
    },
    "required": ["items"]
  },
  "gold_answer": {
    "items": [...]
  },
  "evidence": ["直接支持答案的原文片段，至少2条"],
  "target_section_hint": "目标信息大概位于哪个章节或小节"
}

约束：
- 任务必须可以仅凭当前单页回答，而且答案必须完全能在给定候选片段中找到
- 优先选择需要定位特定章节、表格、列表、参数组、规则组的任务
- gold_answer 必须严格来自页面原文，不要改写
- items 数量控制在 3 到 8 之间
- 不要出 yes/no、摘要、开放问答
- answer_schema 必须和 gold_answer 的结构严格一致
- 如果页面不适合构造困难抽取任务，也要尽量找一个结构化任务
"""


def split_outline_sections(outline_text: str) -> list[dict]:
    lines = [line.rstrip() for line in outline_text.splitlines()]
    sections = []
    current_heading = "Document Start"
    current_lines: list[str] = []

    for line in lines:
        if line.startswith("#"):
            if current_lines:
                sections.append(
                    {
                        "heading": current_heading,
                        "content": "\n".join(current_lines).strip(),
                    }
                )
            current_heading = line
            current_lines = [line]
        else:
            current_lines.append(line)

    if current_lines:
        sections.append(
            {
                "heading": current_heading,
                "content": "\n".join(current_lines).strip(),
            }
        )
    return sections


def score_section(section: dict) -> float:
    content = section["content"]
    length = len(content)
    if length < 350:
        return -1
    bullet_bonus = 200 if "- " in content else 0
    table_bonus = 180 if " | " in content else 0
    code_bonus = 100 if "`" in content else 0
    heading_bonus = 120 if section["heading"].startswith("##") else 60
    capped_length = min(length, 2200)
    return capped_length + bullet_bonus + table_bonus + code_bonus + heading_bonus


def build_section_context(outline_text: str, top_k: int = 4) -> str:
    sections = split_outline_sections(outline_text)
    ranked = sorted(sections, key=score_section, reverse=True)
    selected = [section for section in ranked[:top_k] if score_section(section) > 0]
    blocks = []
    for index, section in enumerate(selected, start=1):
        snippet = section["content"][:1600]
        blocks.append(f"[候选章节 {index}]\n{snippet}")
    return "\n\n".join(blocks)


def validate_payload(payload: dict) -> None:
    required_keys = [
        "query",
        "difficulty_reason",
        "answer_schema",
        "gold_answer",
        "evidence",
        "target_section_hint",
    ]
    for key in required_keys:
        if key not in payload:
            raise ValueError(f"missing key: {key}")

    if not isinstance(payload["query"], str) or not payload["query"].strip():
        raise ValueError("query must be a non-empty string")
    if not isinstance(payload["difficulty_reason"], str) or not payload["difficulty_reason"].strip():
        raise ValueError("difficulty_reason must be a non-empty string")
    if not isinstance(payload["answer_schema"], dict):
        raise ValueError("answer_schema must be an object")
    if not isinstance(payload["gold_answer"], dict):
        raise ValueError("gold_answer must be an object")
    if not isinstance(payload["evidence"], list) or len(payload["evidence"]) < 2:
        raise ValueError("evidence must contain at least two strings")
    if not isinstance(payload["target_section_hint"], str) or not payload["target_section_hint"].strip():
        raise ValueError("target_section_hint must be a non-empty string")

    items = payload["gold_answer"].get("items")
    if not isinstance(items, list):
        raise ValueError("gold_answer.items must be a list")
    if not (3 <= len(items) <= 8):
        raise ValueError(f"gold_answer.items must have 3 to 8 entries, got {len(items)}")


def generate_single_sample(page: dict, index: int, total: int) -> dict:
    processed = json.loads((PROCESSED_ROOT.parent / page["processed_path"]).read_text(encoding="utf-8"))
    section_context = build_section_context(processed["outline_text"])
    print(f"[{index}/{total}] generating sample for {processed['page_id']}")
    client = build_generator_client()
    last_error = None
    for attempt in range(1, 4):
        payload = generator_invoke_json(
            client=client,
            system_prompt=DATASET_SYSTEM_PROMPT,
            user_prompt=(
                f"页面标题：{processed['title']}\n"
                f"页面 URL：{processed['url']}\n"
                f"候选章节片段：\n{section_context}"
            ),
        )
        try:
            validate_payload(payload)
            break
        except Exception as exc:
            last_error = str(exc)
            if attempt == 3:
                raise RuntimeError(
                    f"dataset payload validation failed for {processed['page_id']}: {last_error}"
                ) from exc
    else:
        raise RuntimeError(f"dataset payload validation failed for {processed['page_id']}: {last_error}")

    payload["page_id"] = processed["page_id"]
    payload["url"] = processed["url"]
    payload["title"] = processed["title"]
    payload["source"] = processed["source"]
    payload["outline_chars"] = processed["outline_chars"]
    payload["visible_text_chars"] = processed["visible_text_chars"]
    print(f"[{index}/{total}] done: {payload['query']}")
    return {"index": index, "payload": payload}


def main() -> None:
    ensure_experiment_dirs()
    if (PROCESSED_ROOT / "dataset.json").exists():
        raise SystemExit("Refusing to overwrite the frozen dataset. Use a separate copy.")
    manifest_path = PROCESSED_ROOT / "pages_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    dataset = []
    max_workers = min(4, len(manifest))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(generate_single_sample, page, index, len(manifest))
            for index, page in enumerate(manifest, start=1)
        ]
        for future in as_completed(futures):
            result = future.result()
            dataset.append(result)

    dataset.sort(key=lambda item: item["index"])
    dataset = [item["payload"] for item in dataset]

    output_path = PROCESSED_ROOT / "dataset.json"
    output_path.write_text(
        json.dumps(dataset, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Saved dataset with {len(dataset)} samples to {output_path}")


if __name__ == "__main__":
    main()
