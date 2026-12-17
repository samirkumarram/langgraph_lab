"""YOUR TASK, part 1 (day 12): build the agent loop in plain Python.

Open TASK.md first. The tests in test_agents.py describe exactly what this function must do.
Run them any time:   uv run pytest -q -k plain

An agent is a loop:

    ask the model -> does it want a tool? -> run the tool -> give the result back -> repeat

The dangerous word is "repeat", so the loop needs hard limits (Playbook AG-04) and anything that
changes data needs a human yes (AG-03).
"""

"""Plain Python implementation of the tool-calling agent."""

import json
import time
from dataclasses import dataclass
from typing import Callable

from llm import ChatModel
from tools import Tool, build_tools, execute_tool, validate_arguments

@dataclass
class AgentResult:
    answer: str
    steps: int
    stopped_by: str
    audit: list[str]


def run_agent(
    question: str,
    model: ChatModel,
    approve: Callable[[str], bool],
    tools: dict[str, Tool] | None = None,
    max_steps: int = 6,
    max_seconds: float = 30.0,
) -> AgentResult:
    """Run the plain Python agent loop."""

    available_tools = tools if tools is not None else build_tools()

    messages = [
        {"role": "user", "content": question}
    ]

    audit = []
    start_time = time.monotonic()

    for step in range(1, max_steps + 1):

        if time.monotonic() - start_time >= max_seconds:
            return AgentResult(
                answer="Stopped because the time limit was reached.",
                steps=step - 1,
                stopped_by="time_limit",
                audit=audit,
            )

        reply = model.chat(
            messages,
            [tool.schema() for tool in available_tools.values()],
        )

        messages.append(reply)

        tool_calls = reply.get("tool_calls") or []

        if not tool_calls:
            return AgentResult(
                answer=reply.get("content") or "",
                steps=step,
                stopped_by="answer",
                audit=audit,
            )

        
        for call in tool_calls:
            function = call.get("function", call)
            tool_name = function.get("name")
            arguments = function.get("arguments", {})
            call_id = call.get("id") or call.get("tool_call_id")

            error = None

            # Parse arguments if the model returned JSON text.
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError as exc:
                    error = f"Invalid arguments: {exc}"

            tool = available_tools.get(tool_name)

            # Human approval is required for side-effect tools.
            if error is None and tool is not None and tool.needs_approval:
                if not isinstance(arguments, dict):
                    error = "Invalid arguments: expected a JSON object."
                else:
                    validation_error = validate_arguments(tool, arguments)

                    if validation_error:
                        error = f"invalid arguments: {validation_error}"
                    else:
                        preview = tool.preview(arguments)

                        if not approve(preview):
                            error = "Action denied by human."
                            audit.append(f"{tool_name}: denied by human")

            # Execute read-only tools and approved side-effect tools.
            if error is not None:
                result = error
                if not (tool is not None and tool.needs_approval and error == "Action denied by human."):
                    audit.append(f"{tool_name}: {error}")

            else:
                result, audit_entry = execute_tool(
                    tool_name,
                    tool,
                    arguments,
                )

                audit.append(audit_entry)

            messages.append({
                "role": "tool",
                "tool_call_id": call_id,
                "content": result,
            })

    return AgentResult(
        answer="Stopped because the step limit was reached.",
        steps=max_steps,
        stopped_by="step_limit",
        audit=audit,
    )