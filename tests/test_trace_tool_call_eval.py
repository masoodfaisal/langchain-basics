from __future__ import annotations

import ast
import json
import sys
from argparse import Namespace
from pathlib import Path
from typing import Any

import pytest

from evals import tool_call_online_evaluator as online
from evals import trace_tool_call_eval as ev


def _llm(step: int, text: str, prompt: str = "instructions") -> dict[str, Any]:
    # Mirrors the OTEL LLM spans: one system message in, plain text out.
    return {
        "id": f"llm-{step}",
        "name": "llm_call.account_agent",
        "start_time": f"2026-01-01T00:00:0{step}",
        "inputs": {"messages": [{"role": "system", "content": prompt}]},
        "outputs": {"text": text},
        "extra": {"metadata": {"ls_model_name": "some-model"}},
    }


def _tool(step: int, **overrides: Any) -> dict[str, Any]:
    run = {
        "id": f"tool-{step}",
        "name": "tool_span",
        "run_type": "tool",
        "start_time": f"2026-01-01T00:00:0{step}",
        "inputs": {
            "_toolset_name": "call_knowledge_base",
            "api_key": "sk-should-never-appear",
            "current_agent_instructions": "long boilerplate",
            "query": "statement fees",
        },
        "outputs": {"text": "S$20 per request"},
    }
    run.update(overrides)
    return run


def test_trajectory_is_ordered_and_keeps_only_tool_arguments() -> None:
    root = {"id": "root", "run_type": "chain", "start_time": "2026-01-01T00:00:00"}
    runs = [_llm(3, "final answer"), _tool(2), root, _llm(1, "")]

    steps = ev.build_trajectory(runs)

    assert [step["name"] for step in steps] == [
        "llm_call.account_agent",
        "call_knowledge_base",
        "llm_call.account_agent",
    ]
    text = ev.format_trajectory(steps)
    assert '"query": "statement fees"' in text
    assert "S$20 per request" in text
    assert "sk-should-never-appear" not in text
    assert "long boilerplate" not in text


def test_tool_found_by_input_name() -> None:
    result = ev.evaluate_trace([_llm(1, ""), _tool(2)], "call_knowledge_base")

    assert result["key"] == "called_call_knowledge_base"
    assert result["score"] == 1
    assert "called 1x (step 2)" in result["comment"]


def test_tool_found_by_prefixed_span_name_without_run_type() -> None:
    run = _tool(1, name="execute_tool XXX", inputs={"query": "q"})
    run["extra"] = {"metadata": {"gen_ai.tool.name": "XXX"}}
    del run["run_type"]

    assert ev.evaluate_trace([run], "xxx")["score"] == 1
    # A name that merely ends with the same letters is a different tool.
    assert ev.evaluate_trace([_tool(1, name="tool.my_XXX", inputs={})], "XXX")[
        "score"
    ] == 0


def test_falls_back_to_tool_reported_in_llm_prompt() -> None:
    prompt = "Tool execution completed:\n- Tool called: XXX\n- Tool input: {}"

    result = ev.evaluate_trace([_tool(1), _llm(2, "answer", prompt)], "XXX")

    assert result["score"] == 1
    assert "No tool run is named XXX" in result["comment"]


def test_tool_not_called_lists_the_tools_that_were() -> None:
    result = ev.evaluate_trace([_llm(1, ""), _tool(2), _llm(3, "answer")], "XXX")

    assert result["score"] == 0
    assert "Tools called: call_knowledge_base." in result["comment"]
    assert result["comment"].endswith("Loop: llm -> call_knowledge_base -> llm")


class _Client:
    def __init__(self, roots: list[dict[str, Any]], children: list[Any]) -> None:
        self.roots = roots
        self.children = children
        self.feedback: list[dict[str, Any]] = []

    def list_runs(self, **kwargs: Any) -> list[Any]:
        return self.roots if kwargs.get("is_root") else self.children

    def create_feedback(self, **kwargs: Any) -> None:
        self.feedback.append(kwargs)


def _args(**overrides: Any) -> Namespace:
    values = {
        "project": "p",
        "tool": "call_knowledge_base",
        "trace_id": None,
        "since_minutes": 60,
        "limit": 100,
        "rescore": False,
        "dry_run": False,
        "verbose": False,
        "judge": False,
        "judge_model": "unused",
    }
    values.update(overrides)
    return Namespace(**values)


def _root(run_id: str, **overrides: Any) -> dict[str, Any]:
    root = {"id": run_id, "trace_id": run_id, "session_id": "s", "end_time": "t"}
    root.update(overrides)
    return root


def test_score_traces_writes_feedback_on_root_and_skips_scored_or_running() -> None:
    roots = [
        _root("new"),
        _root("scored", feedback_stats={"called_call_knowledge_base": {"n": 1}}),
        _root("running", end_time=None),
    ]
    client = _Client(roots, [_llm(1, ""), _tool(2)])

    counts = ev.score_traces(client, _args())

    assert counts == {"scored": 1, "called": 1, "skipped": 2}
    assert [(f["run_id"], f["key"], f["score"]) for f in client.feedback] == [
        ("new", "called_call_knowledge_base", 1)
    ]


def test_dry_run_writes_nothing() -> None:
    client = _Client([_root("new")], [_tool(1)])

    counts = ev.score_traces(client, _args(dry_run=True))

    assert counts["scored"] == 1
    assert client.feedback == []


# --- perform_eval: the online code evaluator ---------------------------------


def _paste(monkeypatch: Any, tool: str) -> None:
    monkeypatch.setattr(online, "TARGET_TOOL", tool)


def test_perform_eval_ignores_non_root_runs() -> None:
    child = {"id": "child", "trace_id": "root", "parent_run_id": "root"}
    # Some run payloads omit parent_run_id; the trace ID still gives it away.
    child_without_parent_field = {"id": "child", "trace_id": "root"}
    # A tool run that is itself the target is still not the root run.
    target_tool_run = _tool(1, trace_id="root", parent_run_id="root")

    assert online.perform_eval(child) == {}
    assert online.perform_eval(child_without_parent_field, None) == {}
    assert online.perform_eval(target_tool_run) == {}


def test_perform_eval_walks_child_runs_nested_at_any_depth(
    monkeypatch: Any,
) -> None:
    _paste(monkeypatch, "call_knowledge_base")
    agent = {
        "id": "agent",
        "run_type": "chain",
        "start_time": "2026-01-01T00:00:00",
        "child_runs": [_llm(1, ""), _tool(2), _llm(3, "answer")],
    }
    root = _root("root", child_runs=[agent])

    result = online.perform_eval(root)

    assert result["score"] == 1
    assert "called 1x (step 2)" in result["comment"]
    assert result["comment"].endswith("Loop: llm -> call_knowledge_base -> llm")


def test_perform_eval_reads_the_tool_record_in_the_root_output(
    monkeypatch: Any,
) -> None:
    _paste(monkeypatch, "XXX")
    # The agent's own log format, stored as a JSON string, with a sub-agent's
    # record nested inside a tool's output.
    record = {
        "text": "done",
        "tool_executions": [
            {
                "tool": "Account Agent",
                "input": {},
                "output": {"tool_executions": [{"tool": "XXX", "input": {}}]},
            }
        ],
    }
    root = _root("root", outputs={"response": json.dumps(record)})

    result = online.perform_eval(root)

    assert result["score"] == 1
    assert "Tools recorded: Account Agent, XXX." in result["comment"]


def test_perform_eval_reads_message_style_tool_calls(monkeypatch: Any) -> None:
    _paste(monkeypatch, "XXX")
    messages = [
        {"role": "assistant", "tool_calls": [{"name": "XXX", "args": {}}]},
        {"role": "assistant", "tool_calls": [{"function": {"name": "other"}}]},
    ]

    assert online.perform_eval(_root("r", outputs={"messages": messages}))[
        "score"
    ] == 1


def test_perform_eval_scores_zero_when_the_record_lacks_the_tool(
    monkeypatch: Any,
) -> None:
    _paste(monkeypatch, "XXX")
    root = _root("root", outputs={"tool_executions": [{"tool": "other_tool"}]})
    empty = _root("root", outputs={"text": "hi", "tool_executions": []})

    assert online.perform_eval(root) == {
        "score": 0,
        "comment": "XXX not called. Tools called: other_tool.",
    }
    assert online.perform_eval(empty)["comment"] == (
        "XXX not called. Tools called: none."
    )


def test_perform_eval_fails_when_the_root_run_shows_nothing_about_tools() -> None:
    root = _root("root", outputs={"text": "plain answer"})

    with pytest.raises(RuntimeError, match="no child_runs and no tool-call record"):
        online.perform_eval(root)


def test_evaluator_file_is_inline_standard_library_and_offline() -> None:
    source = Path(online.__file__).read_text()
    tree = ast.parse(source)
    imported = {
        (node.module if isinstance(node, ast.ImportFrom) else alias.name).split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
    }

    assert imported <= set(sys.stdlib_module_names)
    assert imported.isdisjoint({"urllib", "http", "socket", "os", "subprocess"})
    assert "__future__" not in imported
