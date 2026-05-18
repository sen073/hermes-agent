from __future__ import annotations

import base64
from pathlib import Path
from unittest.mock import Mock, patch


def test_mimo_openai_tts_uses_chat_completions_audio_payload(tmp_path: Path):
    from tools.tts_tool import _generate_openai_tts, _is_mimo_chat_audio_backend

    assert _is_mimo_chat_audio_backend(
        "mimo-v2.5-tts",
        "https://token-plan-cn.xiaomimimo.com/v1",
    )

    response = Mock()
    response.raise_for_status.return_value = None
    response.json.return_value = {
        "choices": [
            {
                "message": {
                    "audio": {
                        "data": base64.b64encode(b"FAKEAUDIO").decode("ascii"),
                    }
                }
            }
        ]
    }

    output_path = tmp_path / "mimo.mp3"
    config = {
        "openai": {
            "model": "mimo-v2.5-tts",
            "voice": "冰糖",
            "base_url": "https://token-plan-cn.xiaomimimo.com/v1",
        }
    }

    with patch(
        "tools.tts_tool._resolve_openai_audio_client_config",
        return_value=("test-key", "https://api.openai.com/v1"),
    ), patch("requests.post", return_value=response) as post:
        result = _generate_openai_tts("你好测试", str(output_path), config)

    assert result == str(output_path)
    assert output_path.read_bytes() == b"FAKEAUDIO"
    args, kwargs = post.call_args
    assert args[0] == "https://token-plan-cn.xiaomimimo.com/v1/chat/completions"
    assert kwargs["headers"]["Authorization"] == "Bearer test-key"
    assert kwargs["json"]["model"] == "mimo-v2.5-tts"
    assert kwargs["json"]["messages"] == [{"role": "assistant", "content": "你好测试"}]
    assert kwargs["json"]["audio"] == {"format": "mp3", "voice": "冰糖"}
    assert kwargs["json"]["stream"] is False
