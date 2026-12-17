"""YOUR TASK, part 2 (day 12): build the SAME agent as a LangGraph graph.

Run the tests any time:   uv run pytest -q -k graph

LangGraph is an open-source (MIT) Python library for stateful agents. The ideas:

    STATE          the data that flows through the graph (messages and an audit list)
    NODES          plain functions that read the state and return changes to it
    EDGES          which node runs next; a CONDITIONAL edge chooses the next node
    CHECKPOINTER   saves the state after each step so a graph can pause and resume
    INTERRUPT      pauses the graph and waits for a human; resume with Command(resume=...)

Read, in this order:
  https://docs.langchain.com/oss/python/langgraph/quickstart
  https://docs.langchain.com/oss/python/langgraph/interrupts
  https://docs.langchain.com/oss/python/langgraph/errors/GRAPH_RECURSION_LIMIT

The picture to build:

    START -> llm_call --(model asked for tools?)--> tool_node -> llm_call ...
                      \\--(no)--> END
"""

import json
import operator
from typing import Annotated, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command, interrupt

from llm import ChatModel
from tools import Tool, build_tools, execute_tool, validate_arguments


class AgentState(TypedDict):
    """The state. `Annotated[..., operator.add]` means new items are APPENDED, not replaced.

    Keep secrets out of state: the checkpointer stores it (Playbook ORCH-06).
    """

    messages: Annotated[list[dict], operator.add]
    audit: Annotated[list[str], operator.add]


def build_graph(model: ChatModel, tools: dict[str, Tool] | None = None):
    """Create and compile the graph.

    Hints:
      1. Write a `llm_call(state)` node: ask the model, return {"messages": [reply]}.
      2. Write a `tool_node(state)` node: run each requested tool like the plain agent did. For a tool
         with `needs_approval`, call `interrupt({...})` and only run the tool if the answer is True.
         (The node restarts from the top when resumed, so only the side effect must wait for the answer.)
      3. Write `should_continue(state)`: return "tool_node" when the last message has tool calls, else END.
      4. Build a `StateGraph(AgentState)`, add the nodes and edges, then compile with a checkpointer
         (`InMemorySaver` is fine for the lab; production needs a durable one).
    """
    available_tools = tools if tools is not None else build_tools()

    def llm_call(state: AgentState) -> dict:
        """Ask the model for its next response."""
        reply = model.chat(
            state["messages"],
            [tool.schema() for tool in available_tools.values()],
        )

        return {"messages": [reply]}

    def should_continue(state: AgentState) -> str:
        """Decide whether to execute tools or finish the graph."""

        last_message = state["messages"][-1]

        if last_message.get("tool_calls"):
            return "tool_node"

        return END

    
    def tool_node(state):
        last_message = state["messages"][-1]
        tool_messages = []
        audit_entries = []

        for call in last_message.get("tool_calls", []):
            function = call.get("function", call)
            tool_name = function.get("name")
            arguments = function.get("arguments", {})
            call_id = call.get("id") or call.get("tool_call_id")

            error = None

            # Parse JSON arguments when necessary.
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError as exc:
                    error = f"Invalid arguments: {exc}"

            tool = available_tools.get(tool_name)

            # Ask for human approval before executing side effects.
            if error is None and tool is not None and tool.needs_approval:
                if not isinstance(arguments, dict):
                    error = "Invalid arguments: expected a JSON object."
                else:
                    validation_error = validate_arguments(tool, arguments)

                    if validation_error:
                        error = f"invalid arguments: {validation_error}"
                    else:
                        request = {
                            "tool": tool_name,
                            "arguments": arguments,
                            "preview": tool.preview(arguments),
                        }

                        approved = interrupt(request)

                        if not approved:
                            error = "Action denied by human."

            # Execute only when there is no error or approval denial.
            if error is not None:
                result = error
                audit_entries.append(f"{tool_name}: {error}")

            else:
                result, audit_entry = execute_tool(
                    tool_name,
                    tool,
                    arguments,
                )
                audit_entries.append(audit_entry)

            tool_messages.append({
                "role": "tool",
                "tool_call_id": call_id,
                "content": result,
            })

        return {
            "messages": tool_messages,
            "audit": audit_entries,
        }


    workflow = StateGraph(AgentState)

    # Register the nodes.
    workflow.add_node("llm_call", llm_call)
    workflow.add_node("tool_node", tool_node)

    # Define the starting point.
    workflow.add_edge(START, "llm_call")

    # Decide whether to execute tools or finish.
    workflow.add_conditional_edges(
        "llm_call",
        should_continue,
    )

    # Return to the LLM after tool execution.
    workflow.add_edge("tool_node", "llm_call")

    # Compile with an in-memory checkpointer.
    graph = workflow.compile(
        checkpointer=InMemorySaver()
    )

    return graph


def start(graph, question: str, thread_id: str, max_steps: int = 10) -> dict:
    """Run until the answer, or until a human decision is needed.

    Return {"status": "done", "answer": ..., "audit": [...]} or
           {"status": "needs_approval", "request": <what the human must approve>}.
    Pass `{"configurable": {"thread_id": thread_id}, "recursion_limit": max_steps}` as the config
    on EVERY call (Playbook ORCH-04). A paused run shows up as "__interrupt__" in the result.
    """
    config = {
        "configurable": {
            "thread_id": thread_id
        },
        "recursion_limit": max_steps,
    }

    initial_state = {
        "messages": [
            {"role": "user", "content": question}
        ],
        "audit": [],
    }

    result = graph.invoke(initial_state, config=config)

    if result.get("__interrupt__"):
        return {
            "status": "needs_approval",
            "request": result["__interrupt__"][0].value,
        }

    return {
        "status": "done",
        "answer": result["messages"][-1].get("content", ""),
        "audit": result["audit"],
    }


def resume(graph, thread_id: str, approved: bool, max_steps: int = 10) -> dict:
    """Give the human's decision to a paused graph (same thread ID) and carry on.

    Hint: invoke the graph with `Command(resume=approved)` and the same config.
    Return the same shape as `start`.
    """
    config = {
        "configurable": {
            "thread_id": thread_id
        },
        "recursion_limit": max_steps,
    }

    result = graph.invoke(
        Command(resume=approved),
        config=config,
    )

    if result.get("__interrupt__"):
        return {
            "status": "needs_approval",
            "request": result["__interrupt__"][0].value,
        }

    return {
        "status": "done",
        "answer": result["messages"][-1].get("content", ""),
        "audit": result["audit"],
    }
