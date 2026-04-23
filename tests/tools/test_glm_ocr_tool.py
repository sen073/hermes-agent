import json
from pathlib import Path
from unittest.mock import Mock, patch

import pytest


@pytest.fixture()
def fake_image(tmp_path: Path) -> Path:
    path = tmp_path / "demo.jpg"
    path.write_bytes(b"\xff\xd8\xff\xe0" + b"fakejpg")
    return path


def test_glm_ocr_tool_returns_text_blocks_and_raw(fake_image):
    from tools.glm_ocr_tool import glm_ocr_tool

    mock_resp = Mock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {
        "md_results": "识别出的文字",
        "layout_details": [[
            {"label": "text", "content": "识别出的文字", "bbox_2d": [1, 2, 3, 4]}
        ]],
    }

    with patch("tools.glm_ocr_tool.requests.post", return_value=mock_resp), \
         patch.dict("os.environ", {"GLMOCR_API_KEY": "sk-test"}, clear=False):
        result = json.loads(glm_ocr_tool(image_path=str(fake_image), output_format="all"))

    assert result["success"] is True
    assert result["text"] == "识别出的文字"
    assert result["blocks"][0]["label"] == "text"
    assert result["raw"]["md_results"] == "识别出的文字"


def test_glm_ocr_tool_rejects_missing_file(tmp_path: Path):
    from tools.glm_ocr_tool import glm_ocr_tool

    result = json.loads(glm_ocr_tool(image_path=str(tmp_path / "missing.jpg"), output_format="all"))

    assert result["success"] is False
    assert "File not found" in result["error"]


def test_glm_ocr_tool_rejects_non_image_file(tmp_path: Path):
    from tools.glm_ocr_tool import glm_ocr_tool

    path = tmp_path / "note.txt"
    path.write_text("hello", encoding="utf-8")

    result = json.loads(glm_ocr_tool(image_path=str(path), output_format="all"))

    assert result["success"] is False
    assert "Unsupported image file" in result["error"]


def test_glm_ocr_tool_text_mode_returns_text_only(fake_image):
    from tools.glm_ocr_tool import glm_ocr_tool

    mock_resp = Mock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {"md_results": "只返回文本"}

    with patch("tools.glm_ocr_tool.requests.post", return_value=mock_resp), \
         patch.dict("os.environ", {"GLMOCR_API_KEY": "sk-test"}, clear=False):
        result = json.loads(glm_ocr_tool(image_path=str(fake_image), output_format="text"))

    assert result == {"success": True, "text": "只返回文本"}


def test_check_glm_ocr_requirements_uses_env():
    from tools.glm_ocr_tool import check_glm_ocr_requirements

    with patch.dict("os.environ", {"GLMOCR_API_KEY": "sk-test"}, clear=False):
        result = check_glm_ocr_requirements()

    assert result is True
