"""The tools an agent may call.

LEAST AGENCY (Playbook AG-02, AG-03): give the agent no more power than the task needs.
  * three tools only read or compute, so they run on their own
  * one tool changes something (`create_ticket`), so it is marked `needs_approval`
    and a human must say yes before it runs
Each tool has a name, a description and a JSON schema for its arguments. The model sees only
the schema; WE validate the arguments again before running anything (never trust model output,
Playbook AI-07).
"""

from collections.abc import Callable
from dataclasses import dataclass, field

import math

# A tiny in-memory "ticket system" so the lab needs no external service.
TICKETS = {
    "T-100": {"title": "Printer jams on floor 2", "status": "open"},
    "T-101": {"title": "Cannot reset password", "status": "closed"},
}
CREATED_TICKETS: list[dict] = []  # filled only by create_ticket (the side effect)

DOCS = [
    {"source": "policy-1", "text": "Priority 1 tickets are answered within 15 minutes."},
    {"source": "policy-2", "text": "A loan laptop may be kept for 10 working days."},
]


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict  # JSON schema of the arguments
    run: Callable[[dict], str]
    needs_approval: bool = False
    required: tuple[str, ...] = field(default_factory=tuple)

    def schema(self) -> dict:
        """What we show to the model."""
        return {"name": self.name, "description": self.description, "parameters": self.parameters}

    def preview(self, arguments: dict) -> str:
        """A plain dry-run text for the human who must approve (AG-03)."""
        return f"Would run {self.name} with {arguments}"


def _ticket_lookup(args: dict) -> str:
    ticket = TICKETS.get(args["ticket_id"])
    return f"{args['ticket_id']}: {ticket['title']} ({ticket['status']})" if ticket else "No such ticket."


def _search_docs(args: dict) -> str:
    words = {w.lower() for w in args["query"].split()}
    hits = [d for d in DOCS if words & {w.strip(".,").lower() for w in d["text"].split()}]
    return "\n".join(f"[{d['source']}] {d['text']}" for d in hits) or "No matching documents."


def _convert_units(args: dict) -> str:
    factors = {("km", "mi"): 0.621371, ("mi", "km"): 1.609344, ("kg", "lb"): 2.204623, ("lb", "kg"): 0.453592}
    key = (args["from_unit"], args["to_unit"])
    if key not in factors:
        return "Unsupported conversion."
    return f"{args['value']} {key[0]} = {args['value'] * factors[key]:.3f} {key[1]}"


def _create_ticket(args: dict) -> str:
    ticket = {"id": f"T-{200 + len(CREATED_TICKETS)}", "title": args["title"], "status": "open"}
    CREATED_TICKETS.append(ticket)
    return f"Created {ticket['id']}"


def build_tools() -> dict[str, Tool]:
    obj = lambda props, req: {"type": "object", "properties": props, "required": req}
    tools = [
        Tool(
            "ticket_lookup",
            "Look up one ticket by its ID (read-only).",
            obj({"ticket_id": {"type": "string"}}, ["ticket_id"]),
            _ticket_lookup,
            False,
            ("ticket_id",),
        ),
        Tool(
            "search_docs",
            "Search the policy documents (read-only).",
            obj({"query": {"type": "string"}}, ["query"]),
            _search_docs,
            False,
            ("query",),
        ),
        Tool(
            "convert_units",
            "Convert km/mi or kg/lb (pure calculation).",
            obj(
                {"value": {"type": "number"}, "from_unit": {"type": "string"}, "to_unit": {"type": "string"}},
                ["value", "from_unit", "to_unit"],
            ),
            _convert_units,
            False,
            ("value", "from_unit", "to_unit"),
        ),
        Tool(
            "create_ticket",
            "Create a new ticket. Changes data, so a human must approve.",
            obj({"title": {"type": "string"}}, ["title"]),
            _create_ticket,
            True,
            ("title",),
        ),
    ]
    return {t.name: t for t in tools}

def validate_arguments(tool: Tool, arguments: dict) -> str | None:
    """Validate tool arguments against the tool's parameter schema."""

    properties = tool.parameters.get("properties", {})

    # 1. Check required arguments.
    required = set(tool.required) | set(tool.parameters.get("required", []))
    missing = required - arguments.keys()

    if missing:
        return f"Missing arguments: {', '.join(sorted(missing))}"

    # 2. Reject arguments that the tool does not recognize.
    unknown = arguments.keys() - properties.keys()

    if unknown:
        return f"Unexpected arguments: {', '.join(sorted(unknown))}"

    # 3. Validate each supplied argument.
    for name, value in arguments.items():
        rules = properties[name]
        expected_type = rules.get("type")

        if expected_type == "string":
            if not isinstance(value, str):
                return f"Argument '{name}' must be a string."

            if not value.strip():
                return f"Argument '{name}' cannot be empty."

        elif expected_type == "number":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return f"Argument '{name}' must be a number."

            if not math.isfinite(value):
                return f"Argument '{name}' must be a finite number."

        elif expected_type == "integer":
            if type(value) is not int:
                return f"Argument '{name}' must be an integer."

        # 4. Check optional enum restrictions.
        allowed_values = rules.get("enum")

        if allowed_values is not None and value not in allowed_values:
            return (
                f"Argument '{name}' must be one of: "
                f"{', '.join(map(str, allowed_values))}."
            )

        # 5. Check optional numeric boundaries.
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if "minimum" in rules and value < rules["minimum"]:
                return f"Argument '{name}' must be at least {rules['minimum']}."

            if "maximum" in rules and value > rules["maximum"]:
                return f"Argument '{name}' must be at most {rules['maximum']}."

    return None


def execute_tool(
    tool_name: str,
    tool: Tool | None,
    arguments: object,
) -> tuple[str, str]:
    """Validate and execute one tool call.

    Returns:
        A tuple containing:
        - The result or error message sent back to the model.
        - The audit entry describing what happened.
    """

    # 1. Check whether the requested tool exists.
    if tool is None:
        error = f"Unknown tool: {tool_name}"
        return error, f"{tool_name}: {error}"

    # 2. Check whether arguments are a JSON object.
    if not isinstance(arguments, dict):
        error = "Invalid arguments: expected a JSON object."
        return error, f"{tool_name}: {error}"

    # 3. Validate arguments before executing the tool.
    validation_error = validate_arguments(tool, arguments)

    if validation_error:
        error = f"invalid arguments: {validation_error}"
        return error, f"{tool_name}: {error}"

    # 4. Execute the tool and handle execution errors.
    try:
        result = tool.run(arguments)
        return str(result), f"{tool_name}: ran with {arguments}"

    except Exception as exc:
        error = f"Tool execution failed: {exc}"
        return error, f"{tool_name}: {error}"
