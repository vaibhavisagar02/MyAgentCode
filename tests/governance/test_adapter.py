"""Tests for the LangChain governance adapter."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any, TypedDict
from unittest.mock import MagicMock, patch

import pytest
from uipath.core.adapters import get_adapter_registry, reset_adapter_registry
from uipath.core.governance.exceptions import GovernanceBlockException

from uipath_langchain.governance import register_governance_adapter
from uipath_langchain.governance.adapter import (
    GovernanceCallbackHandler,
    GovernedLangChainAgent,
    LangChainAdapter,
    _add_callback,
)

LOGGER_PATH = "uipath_langchain.governance.adapter.logger"


@pytest.fixture
def evaluator() -> MagicMock:
    return MagicMock()


@pytest.fixture
def adapter() -> LangChainAdapter:
    return LangChainAdapter()


@pytest.fixture
def handler(evaluator: MagicMock) -> GovernanceCallbackHandler:
    return GovernanceCallbackHandler(
        evaluator=evaluator,
        agent_name="test-agent",
        session_id="test-session",
    )


class TestCanHandle:
    def test_returns_true_for_langgraph_compiled_state_graph(
        self, adapter: LangChainAdapter
    ) -> None:
        from langgraph.graph import StateGraph

        class S(TypedDict):
            v: int

        graph = StateGraph(S)
        graph.add_node("n", lambda s: s)
        graph.set_entry_point("n")
        compiled = graph.compile()
        assert adapter.can_handle(compiled) is True

    def test_returns_true_for_langchain_runnable(
        self, adapter: LangChainAdapter
    ) -> None:
        from langchain_core.runnables import RunnableLambda

        runnable = RunnableLambda(lambda x: x)
        assert adapter.can_handle(runnable) is True

    def test_returns_false_for_duck_typed_invoke_ainvoke(
        self, adapter: LangChainAdapter
    ) -> None:
        # A non-LangChain object that merely exposes invoke/ainvoke must
        # NOT be claimed — the adapter only handles LangChain/LangGraph.
        class Duck:
            def invoke(self, x):
                return x

            async def ainvoke(self, x):
                return x

        assert adapter.can_handle(Duck()) is False

    @pytest.mark.parametrize(
        "module_name",
        ["autogen.foo", "crewai.agent", "llama_index.core", "pydantic_ai.bar"],
    )
    def test_returns_false_for_other_frameworks(
        self, adapter: LangChainAdapter, module_name: str
    ) -> None:
        class Foreign:
            def invoke(self, x):
                return x

            async def ainvoke(self, x):
                return x

        Foreign.__module__ = module_name
        assert adapter.can_handle(Foreign()) is False

    def test_returns_false_for_object_without_invoke(
        self, adapter: LangChainAdapter
    ) -> None:
        assert adapter.can_handle(object()) is False

    def test_returns_false_for_object_with_only_invoke(
        self, adapter: LangChainAdapter
    ) -> None:
        class Half:
            def invoke(self, x):
                return x

        assert adapter.can_handle(Half()) is False

    def test_handles_langgraph_import_failure(
        self, monkeypatch: pytest.MonkeyPatch, adapter: LangChainAdapter
    ) -> None:
        monkeypatch.setitem(sys.modules, "langgraph.graph.state", None)
        from langchain_core.runnables import RunnableLambda

        assert adapter.can_handle(RunnableLambda(lambda x: x)) is True

    def test_handles_langchain_core_import_failure(
        self, monkeypatch: pytest.MonkeyPatch, adapter: LangChainAdapter
    ) -> None:
        # With both framework imports unavailable, nothing can be claimed.
        monkeypatch.setitem(sys.modules, "langgraph.graph.state", None)
        monkeypatch.setitem(sys.modules, "langchain_core.runnables", None)

        class Duck:
            def invoke(self, x):
                return x

            async def ainvoke(self, x):
                return x

        assert adapter.can_handle(Duck()) is False


class TestAttach:
    def test_returns_governed_agent(
        self, adapter: LangChainAdapter, evaluator: MagicMock
    ) -> None:
        class Agent:
            callbacks: list[Any] = []

        a = Agent()
        governed = adapter.attach(a, "agent-id", "session-id", evaluator)
        assert isinstance(governed, GovernedLangChainAgent)
        assert governed.unwrapped is a

    def test_injects_callback_into_existing_callback_list(
        self, adapter: LangChainAdapter, evaluator: MagicMock
    ) -> None:
        prior = object()

        class Agent:
            callbacks: list[Any] = [prior]

        a = Agent()
        governed = adapter.attach(a, "id", "session", evaluator)
        assert a.callbacks[0] is prior
        assert a.callbacks[-1] is governed._callback

    def test_replaces_non_list_callbacks_attribute(
        self, adapter: LangChainAdapter, evaluator: MagicMock
    ) -> None:
        sentinel = object()

        class Agent:
            callbacks = sentinel  # truthy but not a list

        a = Agent()
        governed = adapter.attach(a, "id", "session", evaluator)
        assert isinstance(a.callbacks, list)
        assert a.callbacks == [governed._callback]

    def test_injects_into_empty_config(
        self, adapter: LangChainAdapter, evaluator: MagicMock
    ) -> None:
        class Agent:
            config: dict[str, Any] = {}

        a = Agent()
        governed = adapter.attach(a, "id", "session", evaluator)
        assert a.config["callbacks"] == [governed._callback]

    def test_injects_into_none_config(
        self, adapter: LangChainAdapter, evaluator: MagicMock
    ) -> None:
        class Agent:
            config = None

        a = Agent()
        governed = adapter.attach(a, "id", "session", evaluator)
        assert isinstance(a.config, dict)
        assert a.config["callbacks"] == [governed._callback]

    def test_logs_warning_when_no_callback_surface(
        self,
        adapter: LangChainAdapter,
        evaluator: MagicMock,
    ) -> None:
        class Bare:
            pass

        bare = Bare()
        with patch(LOGGER_PATH) as mock_logger:
            adapter.attach(bare, "id", "session", evaluator)
        mock_logger.warning.assert_called_once()
        assert "Could not inject" in mock_logger.warning.call_args.args[0]
        assert not hasattr(bare, "callbacks")
        assert not hasattr(bare, "config")

    def test_callbacks_path_logs_debug(
        self,
        adapter: LangChainAdapter,
        evaluator: MagicMock,
    ) -> None:
        class Agent:
            callbacks: list[Any] = []

        with patch(LOGGER_PATH) as mock_logger:
            adapter.attach(Agent(), "id", "session", evaluator)
        debug_msgs = [c.args[0] for c in mock_logger.debug.call_args_list]
        assert any("agent.callbacks" in m for m in debug_msgs)

    def test_config_path_logs_debug(
        self,
        adapter: LangChainAdapter,
        evaluator: MagicMock,
    ) -> None:
        class Agent:
            config: dict[str, Any] = {}

        with patch(LOGGER_PATH) as mock_logger:
            adapter.attach(Agent(), "id", "session", evaluator)
        debug_msgs = [c.args[0] for c in mock_logger.debug.call_args_list]
        assert any("agent.config" in m for m in debug_msgs)


class TestAdapterMetadata:
    def test_name(self, adapter: LangChainAdapter) -> None:
        assert adapter.name == "LangChain"


class TestGovernedLangChainAgent:
    def _governed(
        self, adapter: LangChainAdapter, evaluator: MagicMock, agent: object
    ) -> GovernedLangChainAgent:
        return adapter.attach(agent, "id", "session", evaluator)

    def test_invoke_injects_callback_and_returns_result(
        self, adapter: LangChainAdapter, evaluator: MagicMock
    ) -> None:
        captured: dict[str, Any] = {}

        class Agent:
            callbacks: list[Any] = []

            def invoke(self, x, config=None, **kw):
                captured["config"] = config
                captured["x"] = x
                return "out"

        gov = self._governed(adapter, evaluator, Agent())
        assert gov.invoke("in") == "out"
        assert captured["x"] == "in"
        assert gov._callback in captured["config"]["callbacks"]

    async def test_ainvoke_injects_callback_and_returns_result(
        self, adapter: LangChainAdapter, evaluator: MagicMock
    ) -> None:
        captured: dict[str, Any] = {}

        class Agent:
            callbacks: list[Any] = []

            async def ainvoke(self, x, config=None, **kw):
                captured["config"] = config
                return "async-out"

        gov = self._governed(adapter, evaluator, Agent())
        assert await gov.ainvoke("in") == "async-out"
        assert gov._callback in captured["config"]["callbacks"]

    def test_stream_yields_chunks_with_callback(
        self, adapter: LangChainAdapter, evaluator: MagicMock
    ) -> None:
        captured: dict[str, Any] = {}

        class Agent:
            callbacks: list[Any] = []

            def stream(self, x, config=None, **kw):
                captured["config"] = config
                yield "a"
                yield "b"

        gov = self._governed(adapter, evaluator, Agent())
        assert list(gov.stream("x")) == ["a", "b"]
        assert gov._callback in captured["config"]["callbacks"]

    async def test_astream_yields_chunks_with_callback(
        self, adapter: LangChainAdapter, evaluator: MagicMock
    ) -> None:
        captured: dict[str, Any] = {}

        class Agent:
            callbacks: list[Any] = []

            async def astream(self, x, config=None, **kw):
                captured["config"] = config
                yield "a"
                yield "b"

        gov = self._governed(adapter, evaluator, Agent())
        chunks = [c async for c in gov.astream("x")]
        assert chunks == ["a", "b"]
        assert gov._callback in captured["config"]["callbacks"]

    def test_ensure_callback_config_with_none(
        self, adapter: LangChainAdapter, evaluator: MagicMock
    ) -> None:
        gov = self._governed(adapter, evaluator, SimpleNamespace(callbacks=[]))
        result = gov._ensure_callback_config(None)
        assert isinstance(result, dict)
        assert result["callbacks"] == [gov._callback]

    def test_ensure_callback_config_preserves_other_keys(
        self, adapter: LangChainAdapter, evaluator: MagicMock
    ) -> None:
        gov = self._governed(adapter, evaluator, SimpleNamespace(callbacks=[]))
        config = {"metadata": {"k": "v"}, "callbacks": []}
        result = gov._ensure_callback_config(config)
        assert result is config
        assert result["metadata"] == {"k": "v"}
        assert gov._callback in result["callbacks"]

    def test_ensure_callback_config_is_idempotent(
        self, adapter: LangChainAdapter, evaluator: MagicMock
    ) -> None:
        gov = self._governed(adapter, evaluator, SimpleNamespace(callbacks=[]))
        first = gov._ensure_callback_config(None)
        second = gov._ensure_callback_config(first)
        assert second["callbacks"].count(gov._callback) == 1

    def test_ensure_callback_config_passes_through_non_dict(
        self, adapter: LangChainAdapter, evaluator: MagicMock
    ) -> None:
        gov = self._governed(adapter, evaluator, SimpleNamespace(callbacks=[]))
        sentinel = ["not", "a", "dict"]
        result = gov._ensure_callback_config(sentinel)
        assert result is sentinel

    def test_getattr_forwards_to_wrapped_agent(
        self, adapter: LangChainAdapter, evaluator: MagicMock
    ) -> None:
        class Agent:
            callbacks: list[Any] = []
            answer = 42

        gov = self._governed(adapter, evaluator, Agent())
        assert gov.answer == 42


class TestCallbackHandlerLLM:
    def test_on_llm_start_invokes_evaluator_with_latest_prompt(
        self, handler: GovernanceCallbackHandler, evaluator: MagicMock
    ) -> None:
        """Only the latest prompt feeds BEFORE_MODEL — prior prompts in a
        batched call would re-fire rules on content the LLM has
        already responded to in earlier batches."""
        handler.on_llm_start({"name": "m"}, ["a", "b"])
        evaluator.evaluate_before_model.assert_called_once()
        kwargs = evaluator.evaluate_before_model.call_args.kwargs
        assert kwargs["model_input"] == "b"
        assert kwargs["agent_name"] == "test-agent"
        assert kwargs["runtime_id"] == "test-session"
        assert kwargs["trace_id"] == handler._trace_id

    def test_on_llm_start_increments_counter(
        self, handler: GovernanceCallbackHandler
    ) -> None:
        handler.on_llm_start({}, ["p"])
        handler.on_llm_start({}, ["p"])
        assert handler._session_state["llm_calls"] == 2

    def test_on_llm_start_empty_prompts(
        self, handler: GovernanceCallbackHandler, evaluator: MagicMock
    ) -> None:
        handler.on_llm_start({}, [])
        assert evaluator.evaluate_before_model.call_args.kwargs["model_input"] == ""

    def test_on_llm_start_propagates_block(
        self, handler: GovernanceCallbackHandler, evaluator: MagicMock
    ) -> None:
        evaluator.evaluate_before_model.side_effect = GovernanceBlockException(
            "blocked"
        )
        with pytest.raises(GovernanceBlockException):
            handler.on_llm_start({}, ["p"])

    def test_on_llm_start_swallows_other_exceptions(
        self,
        handler: GovernanceCallbackHandler,
        evaluator: MagicMock,
    ) -> None:
        evaluator.evaluate_before_model.side_effect = RuntimeError("nope")
        with patch(LOGGER_PATH) as mock_logger:
            handler.on_llm_start({}, ["p"])  # must not raise
        mock_logger.warning.assert_called_once()
        assert "on_llm_start" in mock_logger.warning.call_args.args[0]

    def test_on_chat_model_start_latest_message_only(
        self, handler: GovernanceCallbackHandler, evaluator: MagicMock
    ) -> None:
        """Only the LAST message in the prompt is scanned.

        Without this scoping, a violation in turn 3's user message
        would keep re-firing on every subsequent LLM call because
        that text stays in the prompt for context.
        """
        handler.on_chat_model_start(
            {},
            [[SimpleNamespace(content="hello"), SimpleNamespace(content="world")]],
        )
        model_input = evaluator.evaluate_before_model.call_args.kwargs["model_input"]
        assert model_input == "world"
        assert "hello" not in model_input

    def test_on_chat_model_start_dict_messages_latest_only(
        self, handler: GovernanceCallbackHandler, evaluator: MagicMock
    ) -> None:
        """Dict-shaped (LangGraph state) messages: latest is extracted."""
        handler.on_chat_model_start(
            {},
            [[{"content": "from dict"}, {"role": "user", "content": "another"}]],
        )
        model_input = evaluator.evaluate_before_model.call_args.kwargs["model_input"]
        assert model_input == "another"
        assert "from dict" not in model_input

    def test_on_chat_model_start_dict_message_missing_content(
        self, handler: GovernanceCallbackHandler, evaluator: MagicMock
    ) -> None:
        handler.on_chat_model_start({}, [[{"role": "user"}]])
        assert evaluator.evaluate_before_model.call_args.kwargs["model_input"] == ""

    def test_on_chat_model_start_list_of_blocks_content(
        self, handler: GovernanceCallbackHandler, evaluator: MagicMock
    ) -> None:
        """Multi-block content (text + function_call) is extracted cleanly.

        Regression for the prior ``str(msg.content)`` path which produced
        ``[{'type': ..., 'text': ...}]`` dict-repr noise instead of
        clean text. Field-precise rules can't navigate that shape.
        """
        latest = SimpleNamespace(
            content=[
                {"type": "text", "text": "Here's the answer:"},
                {
                    "type": "function_call",
                    "name": "end_execution",
                    "arguments": '{"content":"Cost: $1,200"}',
                    "id": "fc_abc",
                },
            ]
        )
        handler.on_chat_model_start({}, [[SimpleNamespace(content="old"), latest]])
        model_input = evaluator.evaluate_before_model.call_args.kwargs["model_input"]
        assert "Here's the answer:" in model_input
        assert "Cost: $1,200" in model_input
        # No dict-syntax noise from str(list).
        assert "{'type'" not in model_input

    def test_on_chat_model_start_empty_messages(
        self, handler: GovernanceCallbackHandler, evaluator: MagicMock
    ) -> None:
        handler.on_chat_model_start({}, [])
        assert evaluator.evaluate_before_model.call_args.kwargs["model_input"] == ""

    def test_on_chat_model_start_empty_inner_batch(
        self, handler: GovernanceCallbackHandler, evaluator: MagicMock
    ) -> None:
        handler.on_chat_model_start({}, [[]])
        assert evaluator.evaluate_before_model.call_args.kwargs["model_input"] == ""

    def test_on_chat_model_start_caps_model_input(
        self, handler: GovernanceCallbackHandler, evaluator: MagicMock
    ) -> None:
        """``model_input`` is bounded so a runaway prompt can't dominate scan time."""
        from uipath_langchain.governance.adapter import _BEFORE_MODEL_TEXT_CAP

        huge = SimpleNamespace(content="x" * (_BEFORE_MODEL_TEXT_CAP + 1000))
        handler.on_chat_model_start({}, [[huge]])
        model_input = evaluator.evaluate_before_model.call_args.kwargs["model_input"]
        assert len(model_input) == _BEFORE_MODEL_TEXT_CAP

    def test_on_chat_model_start_block_list_stops_at_remaining_budget(
        self, handler: GovernanceCallbackHandler, evaluator: MagicMock
    ) -> None:
        """The block walk exits early once the per-call cap is exhausted."""
        from uipath_langchain.governance.adapter import _BEFORE_MODEL_TEXT_CAP

        first = "a" * _BEFORE_MODEL_TEXT_CAP  # consumes the entire budget
        latest = SimpleNamespace(
            content=[
                {"type": "text", "text": first},
                {"type": "text", "text": "MUST_NOT_APPEAR"},
            ]
        )
        handler.on_chat_model_start({}, [[latest]])
        model_input = evaluator.evaluate_before_model.call_args.kwargs["model_input"]
        assert "MUST_NOT_APPEAR" not in model_input
        assert len(model_input) == _BEFORE_MODEL_TEXT_CAP

    def test_on_chat_model_start_block_list_skips_non_dict_entries(
        self, handler: GovernanceCallbackHandler, evaluator: MagicMock
    ) -> None:
        """Non-dict entries inside a content list are silently skipped."""
        latest = SimpleNamespace(
            content=[
                "ignored-string-block",
                {"type": "text", "text": "kept"},
                42,
                None,
            ]
        )
        handler.on_chat_model_start({}, [[latest]])
        model_input = evaluator.evaluate_before_model.call_args.kwargs["model_input"]
        assert model_input == "kept"

    def test_on_chat_model_start_propagates_block(
        self, handler: GovernanceCallbackHandler, evaluator: MagicMock
    ) -> None:
        evaluator.evaluate_before_model.side_effect = GovernanceBlockException("x")
        with pytest.raises(GovernanceBlockException):
            handler.on_chat_model_start({}, [[SimpleNamespace(content="x")]])

    def test_on_chat_model_start_swallows_other_exceptions(
        self,
        handler: GovernanceCallbackHandler,
        evaluator: MagicMock,
    ) -> None:
        evaluator.evaluate_before_model.side_effect = RuntimeError("oops")
        with patch(LOGGER_PATH) as mock_logger:
            handler.on_chat_model_start({}, [[SimpleNamespace(content="x")]])
        mock_logger.warning.assert_called_once()
        assert "on_chat_model_start" in mock_logger.warning.call_args.args[0]

    def test_on_llm_end_extracts_plain_text(
        self, handler: GovernanceCallbackHandler, evaluator: MagicMock
    ) -> None:
        gen = SimpleNamespace(text="output", message=None)
        response = SimpleNamespace(generations=[[gen]])
        handler.on_llm_end(response)
        kwargs = evaluator.evaluate_after_model.call_args.kwargs
        assert kwargs["model_output"] == "output"

    def test_on_llm_end_response_without_generations(
        self, handler: GovernanceCallbackHandler, evaluator: MagicMock
    ) -> None:
        handler.on_llm_end(SimpleNamespace())
        assert evaluator.evaluate_after_model.call_args.kwargs["model_output"] == ""

    def test_on_llm_end_propagates_block(
        self, handler: GovernanceCallbackHandler, evaluator: MagicMock
    ) -> None:
        evaluator.evaluate_after_model.side_effect = GovernanceBlockException("x")
        with pytest.raises(GovernanceBlockException):
            handler.on_llm_end(SimpleNamespace(generations=[]))

    def test_on_llm_end_caps_model_output(
        self, handler: GovernanceCallbackHandler, evaluator: MagicMock
    ) -> None:
        """A runaway / batched response is capped so the AFTER_MODEL
        scan budget matches BEFORE_MODEL and the runtime side's cap.
        """
        from uipath_langchain.governance.adapter import _BEFORE_MODEL_TEXT_CAP

        # Many large generations across batched gen_lists.
        gen = SimpleNamespace(text="y" * 50_000, message=None)
        response = SimpleNamespace(generations=[[gen], [gen, gen]])
        handler.on_llm_end(response)
        model_output = evaluator.evaluate_after_model.call_args.kwargs["model_output"]
        assert len(model_output) == _BEFORE_MODEL_TEXT_CAP

    def test_on_llm_end_skips_empty_generation_text(
        self, handler: GovernanceCallbackHandler, evaluator: MagicMock
    ) -> None:
        """Generations with no extractable text don't bloat the output."""
        empty = SimpleNamespace(text="", message=None)
        keep = SimpleNamespace(text="kept", message=None)
        response = SimpleNamespace(generations=[[empty, keep]])
        handler.on_llm_end(response)
        assert evaluator.evaluate_after_model.call_args.kwargs["model_output"] == "kept"

    def test_on_llm_end_swallows_other_exceptions(
        self,
        handler: GovernanceCallbackHandler,
        evaluator: MagicMock,
    ) -> None:
        evaluator.evaluate_after_model.side_effect = RuntimeError("nope")
        with patch(LOGGER_PATH) as mock_logger:
            handler.on_llm_end(SimpleNamespace())
        mock_logger.warning.assert_called_once()
        assert "on_llm_end" in mock_logger.warning.call_args.args[0]

    def test_on_llm_error_logs(
        self,
        handler: GovernanceCallbackHandler,
    ) -> None:
        with patch(LOGGER_PATH) as mock_logger:
            handler.on_llm_error(RuntimeError("boom"))
        mock_logger.warning.assert_called_once()
        assert "LLM error" in mock_logger.warning.call_args.args[0]


class TestExtractGenerationText:
    def test_returns_text_when_present(self) -> None:
        gen = SimpleNamespace(text="hello", message=None)
        assert GovernanceCallbackHandler._extract_generation_text(gen) == "hello"

    def test_falls_back_to_message_string_content(self) -> None:
        gen = SimpleNamespace(text="", message=SimpleNamespace(content="rich"))
        assert GovernanceCallbackHandler._extract_generation_text(gen) == "rich"

    def test_returns_empty_when_message_missing(self) -> None:
        class G:
            text = ""

        assert GovernanceCallbackHandler._extract_generation_text(G()) == ""

    def test_returns_empty_when_message_is_none(self) -> None:
        gen = SimpleNamespace(text="", message=None)
        assert GovernanceCallbackHandler._extract_generation_text(gen) == ""

    def test_extracts_from_block_list_content(self) -> None:
        gen = SimpleNamespace(
            text="",
            message=SimpleNamespace(
                content=[
                    {"type": "text", "text": "alpha"},
                    {"type": "tool_use", "input": {"q": "beta"}},
                ]
            ),
        )
        out = GovernanceCallbackHandler._extract_generation_text(gen)
        assert "alpha" in out
        assert "beta" in out

    def test_block_list_skips_non_dict_entries(self) -> None:
        gen = SimpleNamespace(
            text="",
            message=SimpleNamespace(
                content=["string-entry", {"type": "text", "text": "kept"}]
            ),
        )
        assert GovernanceCallbackHandler._extract_generation_text(gen) == "kept"

    def test_unknown_content_shape_returns_empty(self) -> None:
        gen = SimpleNamespace(text="", message=SimpleNamespace(content=123))
        assert GovernanceCallbackHandler._extract_generation_text(gen) == ""


class TestExtractBlockText:
    def test_plain_text_block(self) -> None:
        assert (
            GovernanceCallbackHandler._extract_block_text(
                {"type": "text", "text": "hello"}
            )
            == "hello"
        )

    def test_function_call_arguments_block(self) -> None:
        assert (
            GovernanceCallbackHandler._extract_block_text(
                {"type": "function_call", "arguments": '{"a":1}'}
            )
            == '{"a":1}'
        )

    def test_thinking_block(self) -> None:
        assert (
            GovernanceCallbackHandler._extract_block_text(
                {"type": "thinking", "thinking": "step by step"}
            )
            == "step by step"
        )

    def test_tool_use_input_extracts_string_values(self) -> None:
        result = GovernanceCallbackHandler._extract_block_text(
            {"type": "tool_use", "input": {"query": "search", "id": "ignored"}}
        )
        assert "search" in result
        assert "ignored" in result  # both are strings; metadata filtering is by key

    def test_input_ignores_non_string_values(self) -> None:
        result = GovernanceCallbackHandler._extract_block_text(
            {"input": {"a": 123, "b": ["nested"], "c": "kept"}}
        )
        assert result == "kept"

    def test_metadata_only_block_returns_empty(self) -> None:
        assert (
            GovernanceCallbackHandler._extract_block_text(
                {"type": "tool_use", "id": "abc", "name": "search", "status": "ok"}
            )
            == ""
        )

    def test_combined_fields_all_collected(self) -> None:
        result = GovernanceCallbackHandler._extract_block_text(
            {
                "type": "tool_use",
                "text": "T",
                "arguments": "A",
                "thinking": "Th",
                "input": {"k": "I"},
            }
        )
        for token in ("T", "A", "Th", "I"):
            assert token in result

    def test_empty_block(self) -> None:
        assert GovernanceCallbackHandler._extract_block_text({}) == ""


class TestCallbackHandlerTools:
    def test_on_tool_start_with_inputs(
        self, handler: GovernanceCallbackHandler, evaluator: MagicMock
    ) -> None:
        handler.on_tool_start({"name": "search"}, "fallback", inputs={"q": "v"})
        kwargs = evaluator.evaluate_tool_call.call_args.kwargs
        assert kwargs["tool_name"] == "search"
        assert kwargs["tool_args"] == {"q": "v"}
        assert kwargs["session_state"] is handler._session_state

    def test_on_tool_start_without_inputs_uses_input_str(
        self, handler: GovernanceCallbackHandler, evaluator: MagicMock
    ) -> None:
        handler.on_tool_start({"name": "calc"}, "1+2")
        kwargs = evaluator.evaluate_tool_call.call_args.kwargs
        assert kwargs["tool_args"] == {"input": "1+2"}

    def test_on_tool_start_unknown_name_when_missing(
        self, handler: GovernanceCallbackHandler, evaluator: MagicMock
    ) -> None:
        handler.on_tool_start({}, "x")
        assert evaluator.evaluate_tool_call.call_args.kwargs["tool_name"] == "unknown"

    def test_on_tool_start_increments_counter(
        self, handler: GovernanceCallbackHandler
    ) -> None:
        handler.on_tool_start({}, "x")
        handler.on_tool_start({}, "y")
        assert handler._session_state["tool_calls"] == 2

    def test_on_tool_start_propagates_block(
        self, handler: GovernanceCallbackHandler, evaluator: MagicMock
    ) -> None:
        evaluator.evaluate_tool_call.side_effect = GovernanceBlockException("no")
        with pytest.raises(GovernanceBlockException):
            handler.on_tool_start({}, "x")

    def test_on_tool_start_swallows_other_exceptions(
        self,
        handler: GovernanceCallbackHandler,
        evaluator: MagicMock,
    ) -> None:
        evaluator.evaluate_tool_call.side_effect = RuntimeError("nope")
        with patch(LOGGER_PATH) as mock_logger:
            handler.on_tool_start({}, "x")
        mock_logger.warning.assert_called_once()
        assert "on_tool_start" in mock_logger.warning.call_args.args[0]

    def test_on_tool_end_with_output(
        self, handler: GovernanceCallbackHandler, evaluator: MagicMock
    ) -> None:
        handler.on_tool_end({"answer": 42})
        kwargs = evaluator.evaluate_after_tool.call_args.kwargs
        assert "42" in kwargs["tool_result"]
        assert kwargs["tool_name"] == "unknown"

    def test_on_tool_end_uses_tool_name_from_run_id(
        self, handler: GovernanceCallbackHandler, evaluator: MagicMock
    ) -> None:
        handler.on_tool_start({"name": "search"}, "q", run_id="run-1")
        handler.on_tool_end("result", run_id="run-1")
        assert evaluator.evaluate_after_tool.call_args.kwargs["tool_name"] == "search"
        # The run_id mapping is cleaned up so a stale entry isn't reused.
        assert "run-1" not in handler._tool_runs

    def test_on_tool_end_unknown_when_run_id_not_recorded(
        self, handler: GovernanceCallbackHandler, evaluator: MagicMock
    ) -> None:
        handler.on_tool_end("r", run_id="never-started")
        assert evaluator.evaluate_after_tool.call_args.kwargs["tool_name"] == "unknown"

    def test_on_tool_start_handles_none_serialized(
        self, handler: GovernanceCallbackHandler, evaluator: MagicMock
    ) -> None:
        handler.on_tool_start(None, "x")  # type: ignore[arg-type]
        assert evaluator.evaluate_tool_call.call_args.kwargs["tool_name"] == "unknown"

    def test_on_tool_end_with_none_output(
        self, handler: GovernanceCallbackHandler, evaluator: MagicMock
    ) -> None:
        handler.on_tool_end(None)
        assert evaluator.evaluate_after_tool.call_args.kwargs["tool_result"] == ""

    def test_on_tool_end_propagates_block(
        self, handler: GovernanceCallbackHandler, evaluator: MagicMock
    ) -> None:
        evaluator.evaluate_after_tool.side_effect = GovernanceBlockException("x")
        with pytest.raises(GovernanceBlockException):
            handler.on_tool_end("out")

    def test_on_tool_end_swallows_other_exceptions(
        self,
        handler: GovernanceCallbackHandler,
        evaluator: MagicMock,
    ) -> None:
        evaluator.evaluate_after_tool.side_effect = RuntimeError("err")
        with patch(LOGGER_PATH) as mock_logger:
            handler.on_tool_end("out")
        mock_logger.warning.assert_called_once()
        assert "on_tool_end" in mock_logger.warning.call_args.args[0]

    def test_on_tool_error_logs(
        self,
        handler: GovernanceCallbackHandler,
    ) -> None:
        with patch(LOGGER_PATH) as mock_logger:
            handler.on_tool_error(RuntimeError("broke"))
        mock_logger.warning.assert_called_once()
        assert "Tool error" in mock_logger.warning.call_args.args[0]

    def test_on_tool_error_pops_run_id_mapping(
        self, handler: GovernanceCallbackHandler
    ) -> None:
        """``on_tool_error`` cleans up ``_tool_runs`` so failed tool calls
        don't accumulate over the lifetime of a governed session.
        """
        handler.on_tool_start({"name": "search"}, "q", run_id="run-err")
        assert handler._tool_runs.get("run-err") == "search"
        handler.on_tool_error(RuntimeError("boom"), run_id="run-err")
        assert "run-err" not in handler._tool_runs

    def test_on_tool_error_without_run_id_does_not_crash(
        self, handler: GovernanceCallbackHandler
    ) -> None:
        # No run_id kwargs — should still log and not raise.
        handler.on_tool_error(RuntimeError("boom"))
        assert handler._tool_runs == {}

    def test_on_tool_start_block_pops_run_id_mapping(
        self, handler: GovernanceCallbackHandler, evaluator: MagicMock
    ) -> None:
        """If BEFORE_TOOL evaluation BLOCKS, the recorded mapping is
        dropped — the tool never runs and ``on_tool_end`` will not fire.
        Leaving the entry would leak across blocked turns.
        """
        evaluator.evaluate_tool_call.side_effect = GovernanceBlockException("nope")
        with pytest.raises(GovernanceBlockException):
            handler.on_tool_start({"name": "search"}, "q", run_id="run-blocked")
        assert "run-blocked" not in handler._tool_runs

    def test_on_tool_start_swallowed_error_preserves_mapping(
        self, handler: GovernanceCallbackHandler, evaluator: MagicMock
    ) -> None:
        """When the evaluator raises a non-block exception, we swallow
        and the tool still runs — the mapping must survive so
        ``on_tool_end`` can resolve the tool name.
        """
        evaluator.evaluate_tool_call.side_effect = RuntimeError("flaky")
        with patch(LOGGER_PATH):
            handler.on_tool_start({"name": "search"}, "q", run_id="run-flaky")
        assert handler._tool_runs.get("run-flaky") == "search"


class TestCallbackHandlerInit:
    def test_session_state_initialized(self, evaluator: MagicMock) -> None:
        h = GovernanceCallbackHandler(
            evaluator=evaluator, agent_name="a", session_id="s"
        )
        assert h._session_state == {"tool_calls": 0, "llm_calls": 0}
        assert h._agent_name == "a"
        assert h._session_id == "s"
        assert h._trace_id  # uuid4 string


class TestRegisterAdapter:
    def setup_method(self, method) -> None:
        reset_adapter_registry()

    def teardown_method(self, method) -> None:
        reset_adapter_registry()
        register_governance_adapter()

    def test_registers_adapter(self) -> None:
        register_governance_adapter()
        names = [a.name for a in get_adapter_registry().get_all()]
        assert names.count("LangChain") == 1

    def test_is_idempotent(self) -> None:
        register_governance_adapter()
        register_governance_adapter()
        register_governance_adapter()
        names = [a.name for a in get_adapter_registry().get_all()]
        assert names.count("LangChain") == 1

    def test_skips_when_adapter_with_same_name_already_present(self) -> None:
        registry = get_adapter_registry()
        # Drop anything the entry-point discovery may have added.
        registry.clear()

        class OtherLang(LangChainAdapter):
            pass

        registry.register(OtherLang())

        register_governance_adapter()

        names = [a.name for a in registry.get_all()]
        assert names.count("LangChain") == 1
        # The pre-existing instance was kept (not replaced).
        assert isinstance(registry.get_all()[0], OtherLang)


class TestAddCallback:
    """Direct tests for the ``_add_callback`` shape-normalizer."""

    def test_none_returns_new_list(self) -> None:
        cb = object()
        container, replaced = _add_callback(None, cb)  # type: ignore[arg-type]
        assert container == [cb]
        assert replaced is True

    def test_list_is_mutated_in_place(self) -> None:
        cb = object()
        existing: list[Any] = []
        container, replaced = _add_callback(existing, cb)  # type: ignore[arg-type]
        assert container is existing
        assert existing == [cb]
        assert replaced is False

    def test_list_is_idempotent(self) -> None:
        cb = object()
        existing: list[Any] = [cb]
        container, replaced = _add_callback(existing, cb)  # type: ignore[arg-type]
        assert existing.count(cb) == 1
        assert replaced is False

    def test_tuple_is_coerced_to_list(self) -> None:
        prior = object()
        cb = object()
        container, replaced = _add_callback((prior,), cb)  # type: ignore[arg-type]
        assert container == [prior, cb]
        assert replaced is True

    def test_base_callback_manager_is_mutated_in_place(self) -> None:
        """A duck-typed callback manager keeps its identity and tracers."""

        class FakeManager:
            def __init__(self) -> None:
                self.handlers: list[Any] = []
                self.inherit_calls: list[bool] = []

            def add_handler(self, handler: Any, inherit: bool) -> None:
                self.handlers.append(handler)
                self.inherit_calls.append(inherit)

        manager = FakeManager()
        prior = object()
        manager.handlers.append(prior)

        cb = object()
        container, replaced = _add_callback(manager, cb)  # type: ignore[arg-type]
        assert container is manager
        assert replaced is False
        assert manager.handlers == [prior, cb]
        assert manager.inherit_calls == [True]

    def test_base_callback_manager_is_idempotent(self) -> None:
        class FakeManager:
            def __init__(self) -> None:
                self.handlers: list[Any] = []

            def add_handler(self, handler: Any, inherit: bool) -> None:
                self.handlers.append(handler)

        cb = object()
        manager = FakeManager()
        manager.handlers.append(cb)
        _add_callback(manager, cb)  # type: ignore[arg-type]
        assert manager.handlers.count(cb) == 1

    def test_non_iterable_falls_back_to_new_list(self) -> None:
        cb = object()
        container, replaced = _add_callback(object(), cb)  # type: ignore[arg-type]
        assert container == [cb]
        assert replaced is True


class TestInjectCallbackShapes:
    """End-to-end injection across the supported callback container shapes."""

    def test_injects_into_tuple_callbacks_via_replacement(
        self, adapter: LangChainAdapter, evaluator: MagicMock
    ) -> None:
        prior = object()

        class Agent:
            callbacks = (prior,)

        a = Agent()
        governed = adapter.attach(a, "id", "session", evaluator)
        assert isinstance(a.callbacks, list)
        assert a.callbacks == [prior, governed._callback]

    def test_injects_into_base_callback_manager_in_place(
        self, adapter: LangChainAdapter, evaluator: MagicMock
    ) -> None:
        class FakeManager:
            def __init__(self) -> None:
                self.handlers: list[Any] = []

            def add_handler(self, handler: Any, inherit: bool) -> None:
                self.handlers.append(handler)

        manager = FakeManager()

        class Agent:
            callbacks = manager

        a = Agent()
        governed = adapter.attach(a, "id", "session", evaluator)
        assert a.callbacks is manager
        assert manager.handlers == [governed._callback]

    def test_injects_into_config_with_tuple_callbacks(
        self, adapter: LangChainAdapter, evaluator: MagicMock
    ) -> None:
        prior = object()

        class Agent:
            config: dict[str, Any] = {"callbacks": (prior,)}

        a = Agent()
        governed = adapter.attach(a, "id", "session", evaluator)
        assert a.config["callbacks"] == [prior, governed._callback]

    def test_ensure_callback_config_with_base_callback_manager(
        self, adapter: LangChainAdapter, evaluator: MagicMock
    ) -> None:
        class FakeManager:
            def __init__(self) -> None:
                self.handlers: list[Any] = []

            def add_handler(self, handler: Any, inherit: bool) -> None:
                self.handlers.append(handler)

        manager = FakeManager()
        gov = adapter.attach(SimpleNamespace(callbacks=[]), "id", "session", evaluator)
        config = {"callbacks": manager}
        result = gov._ensure_callback_config(config)
        assert result is config
        assert result["callbacks"] is manager
        assert manager.handlers == [gov._callback]
