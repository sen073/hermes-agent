from unittest.mock import MagicMock, patch

from agent.context_compressor import ContextCompressor


class TestReplyAwareActiveTaskQualityGate:
    def test_reply_pointer_takes_priority_over_later_ack_turn(self):
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = """## Active Task
好的，继续

## Goal
修复压缩后任务跑偏

## Pending User Asks
None"""

        with patch("agent.context_compressor.get_model_context_length", return_value=100000):
            compressor = ContextCompressor(model="test", quiet_mode=True)

        messages = [
            {"role": "user", "content": "请修复 P1：todo 注入逻辑"},
            {"role": "assistant", "content": "收到，我先看 P1"},
            {"role": "user", "content": '[Replying to: "请修复 P1：todo 注入逻辑"]\n\n先别汇报，直接继续'},
            {"role": "assistant", "content": "好，我继续处理"},
            {"role": "user", "content": "好的，继续"},
        ]

        with patch("agent.context_compressor.call_llm", return_value=mock_response):
            summary = compressor._generate_summary(messages)

        assert '## Active Task\nUser asked: "[Replying to: \\"请修复 P1：todo 注入逻辑\\"]\n\n先别汇报，直接继续"' in summary


class TestTodoSnapshotCompressionPlacement:
    def test_todo_snapshot_injected_as_assistant_reference_not_user(self):
        with patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"}):
            from run_agent import AIAgent

            with patch("run_agent.OpenAI"), patch("run_agent.check_toolset_requirements", return_value={}):
                agent = AIAgent(
                    api_key="test-key",
                    base_url="https://openrouter.ai/api/v1",
                    model="test/model",
                    quiet_mode=True,
                    skip_context_files=True,
                    skip_memory=True,
                )

        agent.context_compressor = MagicMock()
        agent.context_compressor.compress.return_value = [
            {"role": "user", "content": "[CONTEXT COMPACTION — REFERENCE ONLY] summary"},
        ]
        agent.context_compressor.compression_count = 1
        agent._build_system_prompt = MagicMock(return_value="system prompt")
        agent._invalidate_system_prompt = MagicMock()
        agent._todo_store.write([
            {"id": "p1", "content": "收干净 todo 注入逻辑", "status": "in_progress"},
            {"id": "p2", "content": "实现 reply-aware 优先门", "status": "pending"},
        ])

        compressed, _ = agent._compress_context(
            messages=[{"role": "user", "content": "hello"}] * 8,
            system_message="sys",
            approx_tokens=99999,
            task_id="task-1",
        )

        snapshot = compressed[-1]
        assert snapshot["role"] == "assistant"
        assert "REFERENCE ONLY" in snapshot["content"]
        assert "收干净 todo 注入逻辑" in snapshot["content"]


class TestTodoSnapshotHydration:
    def test_hydrates_todo_store_from_assistant_reference_snapshot(self):
        with patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"}):
            from run_agent import AIAgent

            with patch("run_agent.OpenAI"), patch("run_agent.check_toolset_requirements", return_value={}):
                agent = AIAgent(
                    api_key="test-key",
                    base_url="https://openrouter.ai/api/v1",
                    model="test/model",
                    quiet_mode=True,
                    skip_context_files=True,
                    skip_memory=True,
                )

        history = [
            {"role": "user", "content": "before compression"},
            {
                "role": "assistant",
                "content": "\n".join([
                    "[Your active task list was preserved across context compression — REFERENCE ONLY]",
                    "Treat this as background state, not as a new user request.",
                    "- [>] p1. 修复 LCM system 契约 (in_progress)",
                    "- [ ] p2. 补 todo snapshot hydration (pending)",
                ]),
            },
        ]

        agent._hydrate_todo_store(history)

        assert agent._todo_store.read() == [
            {"id": "p1", "content": "修复 LCM system 契约", "status": "in_progress"},
            {"id": "p2", "content": "补 todo snapshot hydration", "status": "pending"},
        ]

