from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

from pydantic import BaseModel, Field, create_model

EXPERIMENTS_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIMENTS_ROOT.parent

if str(EXPERIMENTS_ROOT) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from web_info_extract.recursive_acquisition import HTMLRecursiveExtractor
from experiment_lib import EXTRACTOR_MODEL_NAME, build_extractor_llm


def schema_to_type(schema: Dict[str, Any], model_name: str = "DynamicModel") -> type[Any]:
    schema_type = schema.get("type")
    if schema_type == "object":
        properties = schema.get("properties", {})
        required = set(schema.get("required", []))
        fields = {}
        for key, value in properties.items():
            field_type = schema_to_type(value, model_name=f"{model_name}_{key}")
            default = ... if key in required else None
            fields[key] = (field_type, Field(default=default))
        return create_model(model_name, **fields)  # type: ignore[arg-type]

    if schema_type == "array":
        item_type = schema_to_type(schema.get("items", {}), model_name=f"{model_name}Item")
        return List[item_type]  # type: ignore[index]

    if isinstance(schema_type, list):
        non_null_types = [item for item in schema_type if item != "null"]
        if len(non_null_types) == 1:
            return schema_to_type({**schema, "type": non_null_types[0]}, model_name=model_name)
        return Any

    primitive_map = {
        "string": str,
        "integer": int,
        "number": float,
        "boolean": bool,
        "null": type(None),
    }
    return primitive_map.get(schema_type, Any)


def build_json_model(answer_schema: Dict[str, Any], model_name: str) -> type[BaseModel]:
    root_type = schema_to_type(answer_schema, model_name=model_name)
    if isinstance(root_type, type) and issubclass(root_type, BaseModel):
        return root_type
    return create_model(model_name, __root__=(root_type, ...))  # type: ignore[arg-type]


def run_true_recursive_acquisition(
    query: str,
    answer_schema: Dict[str, Any],
    url: str,
    html: str,
    min_frontier_candidates: int = 20,
    max_frontier_candidates: int = 40,
    max_frontier_depth: int = 4,
    max_node_str_num: int = 500,
    llm_timeout: float = 180.0,
    model_name: str = EXTRACTOR_MODEL_NAME,
) -> Any:
    llm_client = build_extractor_llm(model_name=model_name)
    llm_client.time_out = llm_timeout
    try:
        json_model = build_json_model(answer_schema, model_name="ExperimentOutputModel")
        extractor = HTMLRecursiveExtractor(
            llm_client=llm_client,
            urls=[url],
            htmls=[html],
            query=query,
            json_model=json_model,
            min_frontier_candidates=min_frontier_candidates,
            max_frontier_candidates=max_frontier_candidates,
            max_frontier_depth=max_frontier_depth,
            max_node_str_num=max_node_str_num,
        )
        result = extractor.extract_from_html(max_extract_attempts=5)
        if isinstance(result, list) and result:
            return result[0]
        return result
    finally:
        llm_client.client.close()


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: python experiments/true_recursive_acquisition_runner.py <input-json>")
    input_path = Path(sys.argv[1])
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    result = run_true_recursive_acquisition(
        query=payload["query"],
        answer_schema=payload["answer_schema"],
        url=payload["url"],
        html=payload["main_html"],
    )
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
