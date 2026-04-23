import base64
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List

import requests

from tools.registry import registry, tool_error

logger = logging.getLogger(__name__)

_GLM_OCR_SCHEMA = {
    "name": "glm_ocr",
    "description": "Use GLM-OCR as a dedicated fallback OCR tool for image text/layout extraction. Best for Chinese screenshots, posters, and document-like images when you want OCR results separate from general vision analysis.",
    "parameters": {
        "type": "object",
        "properties": {
            "image_path": {"type": "string", "description": "Local image path to OCR."},
            "output_format": {
                "type": "string",
                "enum": ["all", "text"],
                "description": "Return full OCR payload or only recognized text.",
            },
        },
        "required": ["image_path"],
    },
}

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"}
_ENDPOINT = "https://open.bigmodel.cn/api/paas/v4/layout_parsing"


def check_glm_ocr_requirements() -> bool:
    return bool(os.getenv("GLMOCR_API_KEY", "").strip())


def _flatten_layout_blocks(raw: Dict[str, Any]) -> List[Dict[str, Any]]:
    blocks: List[Dict[str, Any]] = []
    results = raw.get("results")
    if isinstance(results, list):
        for item in results:
            if isinstance(item, dict):
                blocks.append(item)
    layout_details = raw.get("layout_details")
    if isinstance(layout_details, list):
        for row in layout_details:
            if isinstance(row, list):
                for item in row:
                    if isinstance(item, dict):
                        blocks.append(item)
            elif isinstance(row, dict):
                blocks.append(row)
    return blocks


def glm_ocr_tool(image_path: str, output_format: str = "all") -> str:
    path = Path(image_path).expanduser()
    if not path.exists():
        return tool_error(f"File not found: {path}", success=False)
    if path.suffix.lower() not in _IMAGE_EXTS:
        return tool_error(f"Unsupported image file: {path.name}", success=False)

    api_key = os.getenv("GLMOCR_API_KEY", "").strip()
    if not api_key:
        return tool_error("GLMOCR_API_KEY is not configured", success=False)

    mime = "image/jpeg" if path.suffix.lower() in {".jpg", ".jpeg"} else f"image/{path.suffix.lower().lstrip('.')}"
    data_url = f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"

    headers = {
        "Authorization": api_key,
        "Content-Type": "application/json",
    }
    body = {
        "model": "glm-ocr",
        "file": data_url,
    }

    try:
        response = requests.post(_ENDPOINT, headers=headers, json=body, timeout=60)
        response.raise_for_status()
        raw = response.json()
    except Exception as exc:
        logger.warning("glm_ocr failed: %s", exc)
        return tool_error(f"GLM-OCR request failed: {exc}", success=False)

    text = str(raw.get("md_results") or "")
    blocks = _flatten_layout_blocks(raw)

    if output_format == "text":
        return json.dumps({"success": True, "text": text}, ensure_ascii=False)

    return json.dumps(
        {
            "success": True,
            "text": text,
            "blocks": blocks,
            "raw": raw,
        },
        ensure_ascii=False,
    )


registry.register(
    name="glm_ocr",
    toolset="vision",
    schema=_GLM_OCR_SCHEMA,
    handler=lambda args, **kw: glm_ocr_tool(
        image_path=args.get("image_path", ""),
        output_format=args.get("output_format", "all"),
    ),
    check_fn=check_glm_ocr_requirements,
    requires_env=["GLMOCR_API_KEY"],
    emoji="🔠",
)
