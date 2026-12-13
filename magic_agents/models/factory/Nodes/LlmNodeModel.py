from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from magic_agents.models.factory.Nodes.BaseNodeModel import BaseNodeModel
from magic_agents.models.coordination import MessagingConfig


def normalize_reasoning_effort(value: Any) -> Optional[str]:
    """Effort names belong to providers; only validate type and trim whitespace."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("reasoning_effort must be a string or null")
    return value.strip() or None


class RemoteTools(BaseModel):
    """An opaque host connection alias and the names it may execute from the node's tools."""

    model_config = ConfigDict(extra='forbid', strict=True)
    connection: str = Field(pattern=r'^[a-zA-Z0-9_-]+$')
    execute: list[str] = Field(min_length=1)

    @field_validator('execute')
    @classmethod
    def check_names(cls, value):
        if any(not name.strip() for name in value) or len(set(value)) != len(value):
            raise ValueError("Expected distinct tool names")
        return value


class AgentExecutionConfig(BaseModel):
    """Serializable limits for the agent loop, separate from provider kwargs."""

    model_config = ConfigDict(extra='forbid', strict=True, allow_inf_nan=False)

    remote_tools: Optional[RemoteTools] = None
    max_iterations: int = Field(default=150, ge=1)
    wall_clock_timeout: Optional[float] = Field(default=None, gt=0)
    per_tool_timeout: float = Field(default=30.0, gt=0)
    max_parallel_tools: int = Field(default=8, ge=1)
    # Size limit of one tool result, in characters: it protects the model's
    # context window (every result goes back to the model). An output over it
    # is never cut; the model gets magic-llm's ToolOutputLimitError result.
    max_output_chars: int = Field(default=50000, ge=1)
    deduplicate: bool = False
    builtin_todo_tools: bool = Field(
        default=False,
        description="Offer magic-llm's built-in todowrite/todoread tools to the model in the agent loop "
                    "(their schemas are added to the request's tools). Off unless set. Never offered to a messaging "
                    "participant, nor to an llm with executed tools in a graph with a coordination block.")

    @field_validator('max_output_chars')
    @classmethod
    def _fits_the_limit_result(cls, value: int) -> int:
        from magic_agents.util.tool_output import check_tool_output_limit
        return check_tool_output_limit(value, 'agent_config.max_output_chars')


class StructuredOutputConfig(BaseModel):
    """The JSON Schema the reply must follow (magic-llm ``StructuredOutput``).

    ``schema`` may be left out when the llm's ``schema`` input supplies it; the
    input wins over this field. ``name`` and ``strict`` are sent where the
    provider has them (OpenAI-compatible Chat Completions, Responses).
    """

    model_config = ConfigDict(extra='forbid', populate_by_name=False)

    json_schema: Optional[dict[str, Any]] = Field(
        default=None, alias='schema',
        description="A JSON Schema object. Optional when the schema input is connected.")
    name: str = Field(default='response', min_length=1,
                      description="Schema name sent to providers that take one.")
    strict: bool = Field(default=True, description="Strict schema adherence, where the provider has the option.")
    description: Optional[str] = Field(default=None, description="Schema description, where the provider takes one.")
    on_unsupported: Literal['fail', 'json_output'] = Field(
        default='fail',
        description="When the provider path has no structured-output mechanism (PROVIDER_FEATURE_UNSUPPORTED, "
                    "raised before any request): 'fail', or 'json_output': ask once more without it, with the "
                    "instruction and the schema in a system message, and validate the reply against the schema.")
    instruction: Optional[str] = Field(
        default=None, min_length=1,
        description="The system message text of the json_output path; the schema follows on the next line. "
                    "Unset: magic_agents.node_system.NodeLLM.STRUCTURED_OUTPUT_JSON_INSTRUCTION.")

    @model_validator(mode='after')
    def _valid_json_schema(self):
        if self.json_schema is not None:
            from magic_llm import StructuredOutput
            # Raises ValueError naming the invalid part of the schema.
            StructuredOutput(schema=self.json_schema, name=self.name, strict=self.strict,
                             description=self.description)
        return self

    def request(self, schema: Optional[dict] = None) -> dict:
        """The ``structured_output`` request option, with ``schema`` from the input when given."""
        return {'schema': schema if schema is not None else self.json_schema, 'name': self.name,
                'strict': self.strict, 'description': self.description}


class LlmNodeModel(BaseNodeModel):
    """
    LLM node model - accepts various field names from JSON.
    The JSON definition is the source of truth.
    """
    top_p: Optional[float] = None
    stream: Optional[bool] = False
    json_output: Optional[bool] = False
    json_mode: Optional[bool] = None  # alias for json_output
    temperature: Optional[float] = None
    reasoning_effort: Optional[str] = Field(
        default=None,
        description="Provider-defined reasoning effort. Empty/null inherits defaults; "
                    "OpenAI suggestions are none, minimal, low, medium, high, xhigh, max."
    )

    _normalize_reasoning_effort = field_validator('reasoning_effort', mode='before')(normalize_reasoning_effort)
    reasoning_budget_tokens: Optional[int] = Field(
        default=None, ge=1,
        description="Reasoning token budget, for providers that take one (Anthropic, Gemini). "
                    "A provider without a budget setting fails the call before any request."
    )
    structured_output: Optional[StructuredOutputConfig] = Field(
        default=None,
        description="Ask the provider for a reply that follows a JSON Schema and validate it; the parsed "
                    "reply is the 'structured' output. The schema input supplies or replaces the schema."
    )

    max_tokens: Optional[int] = None
    max_output_tokens: Optional[int] = None  # alias for max_tokens
    iterate: Optional[bool] = False  # if true, rerun this LLM node on each Loop iteration
    # History written on the node, used when no chat is wired (build() gives the
    # run's history to chat nodes only).
    history_messages: Optional[list[dict[str, Any]]] = None
    agent_config: Optional[AgentExecutionConfig] = None
    tool_manifest: bool = Field(
        default=False,
        description="Start the agent loop's system prompt with a markdown manifest of its tools (each "
                    "tool's name, description, parameter names and types and source node; task subagent "
                    "tools; the instructions of connected MCP servers), followed by a blank line. Applies "
                    "when the llm runs executed tools or subagents, and not to a continuation. Off unless set.")
    messaging: Optional[MessagingConfig] = None

    # Budget of the history written on this node (no chat wired)
    max_messages: Optional[int] = Field(
        default=None, ge=1,
        description="Most messages other than system messages the request carries when the conversation "
                    "arrives as a list (no chat node), the message input included. Applied once by "
                    "magic-llm's ModelChat when the request is sent: whole older turns left out; over it "
                    "with the current turn alone: COMPLETE_CONTEXT_EXCEEDS_MESSAGE_LIMIT. No default: "
                    "without it the conversation is sent whole."
    )
    max_input_tokens: Optional[int] = Field(
        default=None, ge=1,
        description="Token budget of the request when no chat is wired, applied once by "
                    "magic-llm's ModelChat when it is sent (whole older turns left out; over it "
                    "with only system messages and the current turn: COMPLETE_CONTEXT_EXCEEDS_TOKEN_LIMIT)."
    )
    truncation_strategy: Literal['tail', 'token_budget'] = Field(
        default='tail',
        description="Windowing strategy: 'tail' (max_messages window, then the token budget), "
                    "'token_budget' (the token budget alone; max_messages is not applied)."
    )
    model: Optional[str] = Field(
        default=None,
        description="Model name for usage/logging tracking. "
                    "Does not affect windowing. "
                    "Optional — purely informational."
    )

    @model_validator(mode='after')
    def resolve_aliases(self):
        """Resolve fields from alternative names (JSON-first approach)."""
        if self.json_output is False and self.json_mode is True:
            self.json_output = True
        if self.max_tokens is None and self.max_output_tokens is not None:
            self.max_tokens = self.max_output_tokens
        return self
