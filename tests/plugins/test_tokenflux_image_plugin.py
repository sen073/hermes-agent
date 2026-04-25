import os
from unittest.mock import Mock, patch


def test_tokenflux_image_provider_registers_and_is_available(monkeypatch):
    from agent.image_gen_registry import _reset_for_tests, get_provider
    from hermes_cli.plugins import _ensure_plugins_discovered

    _reset_for_tests()
    monkeypatch.setenv("TOKENFLUX_IMAGE_API_KEY", "tf-test-key")

    _ensure_plugins_discovered()
    provider = get_provider("tokenflux-image")

    assert provider is not None
    assert provider.name == "tokenflux-image"
    assert provider.display_name == "TokenFlux Image"
    assert provider.is_available() is True
    assert provider.default_model() == "gpt-image-2"


def test_tokenflux_image_provider_becomes_active_from_config(monkeypatch):
    from agent.image_gen_registry import _reset_for_tests, get_active_provider
    from hermes_cli.plugins import _ensure_plugins_discovered

    _reset_for_tests()
    monkeypatch.setenv("TOKENFLUX_IMAGE_API_KEY", "tf-test-key")

    fake_cfg = {
        "image_gen": {
            "provider": "tokenflux-image",
        }
    }

    with patch("hermes_cli.config.load_config", return_value=fake_cfg):
        _ensure_plugins_discovered()
        active = get_active_provider()

    assert active is not None
    assert active.name == "tokenflux-image"


def test_tokenflux_image_provider_generate_saves_png(tmp_path, monkeypatch):
    from agent.image_gen_registry import _reset_for_tests, get_provider
    from hermes_cli.plugins import _ensure_plugins_discovered

    _reset_for_tests()
    monkeypatch.setenv("TOKENFLUX_IMAGE_API_KEY", "tf-test-key")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    _ensure_plugins_discovered()
    provider = get_provider("tokenflux-image")
    assert provider is not None

    mock_resp = Mock()
    mock_resp.ok = True
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {
        "data": [{"b64_json": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aK6QAAAAASUVORK5CYII="}]
    }

    with patch("plugins.image_gen.tokenflux_image.requests.post", return_value=mock_resp):
        result = provider.generate(prompt="test prompt", aspect_ratio="landscape")

    assert result["success"] is True
    assert result["provider"] == "tokenflux-image"
    assert result["model"] == "gpt-image-2"
    assert os.path.exists(result["image"])
