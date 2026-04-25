import json

import pytest

from tools import send_message_tool as smt


def test_handle_send_requires_message_or_attachment(tmp_path):
    result = json.loads(smt._handle_send({"target": "discord:123"}))
    assert "error" in result
    assert "attachment_path" in result["error"]


def test_handle_send_rejects_missing_attachment_file(tmp_path):
    missing = tmp_path / "missing.md"
    result = json.loads(
        smt._handle_send({
            "target": "discord:123",
            "attachment_path": str(missing),
        })
    )
    assert "error" in result
    assert "Attachment file not found" in result["error"]


def test_handle_send_allows_attachment_without_message(monkeypatch, tmp_path):
    f = tmp_path / "note.md"
    f.write_text("# hi\n")

    captured = {}

    async def fake_send_to_platform(platform, pconfig, chat_id, message, thread_id=None, media_files=None, attachment_path=None):
        captured["platform"] = platform
        captured["chat_id"] = chat_id
        captured["message"] = message
        captured["thread_id"] = thread_id
        captured["media_files"] = media_files
        captured["attachment_path"] = attachment_path
        return {"success": True, "platform": "discord", "attachment": attachment_path}

    monkeypatch.setattr(smt, "_maybe_skip_cron_duplicate_send", lambda *a, **k: None)
    monkeypatch.setattr("model_tools._run_async", lambda coro: __import__('asyncio').run(coro))
    monkeypatch.setattr(smt, "_send_to_platform", fake_send_to_platform)

    class DummyHome:
        chat_id = "123"

    class DummyConfig:
        platforms = {}
        def get_home_channel(self, platform):
            return DummyHome()

    class DummyPlatform:
        DISCORD = "discord"
        TELEGRAM = "telegram"
        SLACK = "slack"
        WHATSAPP = "whatsapp"
        SIGNAL = "signal"
        BLUEBUBBLES = "bluebubbles"
        QQBOT = "qqbot"
        MATRIX = "matrix"
        MATTERMOST = "mattermost"
        HOMEASSISTANT = "homeassistant"
        DINGTALK = "dingtalk"
        FEISHU = "feishu"
        WECOM = "wecom"
        WECOM_CALLBACK = "wecom_callback"
        WEIXIN = "weixin"
        EMAIL = "email"
        SMS = "sms"

    class DummyPlatformConfig:
        enabled = True
        token = "x"
        extra = {}
        api_key = ""

    dummy_config = DummyConfig()
    dummy_config.platforms = {DummyPlatform.DISCORD: DummyPlatformConfig()}

    monkeypatch.setattr("gateway.config.load_gateway_config", lambda: dummy_config)
    monkeypatch.setattr("gateway.config.Platform", DummyPlatform)
    monkeypatch.setattr("gateway.session_context.get_session_env", lambda *a, **k: "cli")
    monkeypatch.setattr("gateway.mirror.mirror_to_session", lambda *a, **k: True)

    result = json.loads(
        smt._handle_send({
            "target": "discord",
            "attachment_path": str(f),
        })
    )

    assert result["success"] is True
    assert captured["message"] == ""
    assert captured["attachment_path"] == str(f)


@pytest.mark.asyncio
async def test_send_to_platform_discord_appends_attachment_into_media_files(tmp_path):
    f = tmp_path / "plan.md"
    f.write_text("# test\n")

    calls = []

    async def fake_send_discord(token, chat_id, message, thread_id=None, media_files=None):
        calls.append({
            "token": token,
            "chat_id": chat_id,
            "message": message,
            "thread_id": thread_id,
            "media_files": media_files,
        })
        return {"success": True, "platform": "discord", "chat_id": chat_id, "message_id": "42"}

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(smt, "_send_discord", fake_send_discord)
    try:
        class DummyPlatform:
            DISCORD = "discord"
            TELEGRAM = "telegram"
            SLACK = "slack"
            WEIXIN = "weixin"
            MATRIX = "matrix"
            SIGNAL = "signal"
            WHATSAPP = "whatsapp"
            EMAIL = "email"
            SMS = "sms"
            MATTERMOST = "mattermost"
            HOMEASSISTANT = "homeassistant"
            DINGTALK = "dingtalk"
            FEISHU = "feishu"
            WECOM = "wecom"
            BLUEBUBBLES = "bluebubbles"
            QQBOT = "qqbot"

        class DummyBaseAdapter:
            @staticmethod
            def truncate_message(message, max_len, len_fn=None):
                return [message]
            @staticmethod
            def extract_media(message):
                return [], message

        class DummyPconfig:
            token = "x"
            extra = {}
            api_key = ""

        result = await smt._send_to_platform(
            DummyPlatform.DISCORD,
            DummyPconfig(),
            "123",
            "",
            thread_id="456",
            media_files=[],
            attachment_path=str(f),
            _base_adapter_cls=DummyBaseAdapter,
            _platform_cls=DummyPlatform,
            _discord_send_fn=fake_send_discord,
        )

        assert result["success"] is True
        assert len(calls) == 1
        assert calls[0]["media_files"] == []
        assert calls[0]["thread_id"] == "456"
    finally:
        monkeypatch.undo()



