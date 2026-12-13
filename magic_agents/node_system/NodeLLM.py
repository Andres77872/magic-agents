from contextlib import aclosing
import copy
import json
import re
import uuid
import logging
from typing import Any, Optional, TYPE_CHECKING

from magic_agents.util.llm_usage import merge_provider_extra, usage_detail_outputs
from magic_llm import MagicLLM
from magic_llm.model import ModelChat
from magic_llm.model.ModelChatStream import ChatCompletionModel, ChoiceModel, DeltaModel

from magic_agents.models.factory.Nodes import LlmNodeModel
from magic_agents.models.factory.Nodes.LlmNodeModel import normalize_reasoning_effort
from magic_agents.node_system.Node import Node
from magic_agents.node_system.NodeChat import systems_first
from magic_agents.util.primitive_coercion import coerce_primitive_by_type, input_has_value
from magic_agents.mcp.errors import ToolNameCollisionError
from magic_agents.registry import (NodeDefinition, NodeMode, Port, PortFamily, PortType as T, all_of,
                                   any_of, field_equals, register_node)

if TYPE_CHECKING:
    from magic_llm.agent import TaskManifest, SubagentBundle
    from magic_agents.hooks.hook_registry import HookRegistry

logger = logging.getLogger(__name__)

#: The llm has nothing to answer: no message and a conversation that does not end
#: with a user message or tool results.
LLM_INPUT_MISSING = 'LLM_INPUT_MISSING'
#: The chat input carries something that is not a conversation.
LLM_CHAT_INVALID = 'LLM_CHAT_INVALID'
#: json_output is on and the reply has no JSON, or its JSON does not parse.
LLM_JSON_OUTPUT_INVALID = 'LLM_JSON_OUTPUT_INVALID'
#: The system message ``structured_output.on_unsupported: "json_output"`` adds
#: when the provider path has no structured-output mechanism (unless
#: ``structured_output.instruction`` replaces it); the schema follows on the next line.
STRUCTURED_OUTPUT_JSON_INSTRUCTION = ('Reply with only a JSON value, and no other text, that is valid against '
                                      'this JSON Schema:')


class NodeLLM(Node):
    """
    LLM node - handle names are configurable via JSON data.handles.
    JSON is the source of truth for all handle names.
    """
    # Connected tools whose calls wait for approval, by name (set by _collect_tools).
    _tool_approvals: dict = {}
    # Default handle names - can be overridden by JSON data.handles
    DEFAULT_INPUT_CLIENT_PROVIDER = 'handle-client-provider'
    DEFAULT_INPUT_CHAT = 'handle-chat'
    DEFAULT_INPUT_SKILLS = 'handle-skills'
    DEFAULT_INPUT_SYSTEM_CONTEXT = 'handle-system-context'
    DEFAULT_INPUT_USER_MESSAGE = 'handle_user_message'
    DEFAULT_INPUT_TEMPERATURE = 'handle-llm-temperature'
    DEFAULT_INPUT_TOP_P = 'handle-llm-top_p'
    DEFAULT_INPUT_MAX_TOKENS = 'handle-llm-max_tokens'
    DEFAULT_INPUT_REASONING_EFFORT = 'handle-llm-reasoning_effort'
    DEFAULT_INPUT_STREAM = 'handle-llm-stream'
    DEFAULT_INPUT_ITERATE = 'handle-llm-iterate'
    DEFAULT_INPUT_JSON_OUTPUT = 'handle-llm-json_output'
    DEFAULT_INPUT_SCHEMA = 'handle-llm-schema'
    # Output handles
    DEFAULT_OUTPUT_CONTENT = 'handle_streaming_content'
    DEFAULT_OUTPUT_GENERATED = 'handle_generated_content'
    DEFAULT_OUTPUT_TOOL_CALLS = 'handle-tool-calls'
    DEFAULT_OUTPUT_STRUCTURED = 'handle_structured_output'
    DEFAULT_OUTPUT_REASONING = 'handle_reasoning_content'
    DEFAULT_OUTPUT_REASONING_STREAM = 'handle_streaming_reasoning'
    # Tool input handle prefix — dynamic collection from tool-prefixed handles
    DEFAULT_INPUT_TOOL_PREFIX = 'handle-tool-'
    # Engines known to NOT support tools via kwargs
    _UNSUPPORTED_ENGINES = {'cohere', 'cloudflare'}

    def __init__(self,
                 data: LlmNodeModel,
                 node_id: str,
                 debug: bool = False,
                 handles: Optional[dict] = None,
                 tool_service=None,
                 **kwargs):
        super().__init__(
            debug=debug,
            node_id=node_id,
            **kwargs)
        # Allow JSON to override handle names
        handles = handles or {}
        self.INPUT_HANDLER_CLIENT_PROVIDER = handles.get('client_provider', handles.get('client', self.DEFAULT_INPUT_CLIENT_PROVIDER))
        self.INPUT_HANDLER_CHAT = handles.get('chat', self.DEFAULT_INPUT_CHAT)
        self.INPUT_HANDLER_SKILLS = handles.get('skills', self.DEFAULT_INPUT_SKILLS)
        self.INPUT_HANDLER_SYSTEM_CONTEXT = handles.get('system_context', handles.get('system', self.DEFAULT_INPUT_SYSTEM_CONTEXT))
        self.INPUT_HANDLER_USER_MESSAGE = handles.get('user_message', handles.get('message', self.DEFAULT_INPUT_USER_MESSAGE))
        self.INPUT_HANDLER_TEMPERATURE = handles.get('temperature', self.DEFAULT_INPUT_TEMPERATURE)
        self.INPUT_HANDLER_TOP_P = handles.get('top_p', self.DEFAULT_INPUT_TOP_P)
        self.INPUT_HANDLER_MAX_TOKENS = handles.get('max_tokens', self.DEFAULT_INPUT_MAX_TOKENS)
        self.INPUT_HANDLER_REASONING_EFFORT = handles.get('reasoning_effort', self.DEFAULT_INPUT_REASONING_EFFORT)
        self.INPUT_HANDLER_STREAM = handles.get('stream', self.DEFAULT_INPUT_STREAM)
        self.INPUT_HANDLER_ITERATE = handles.get('iterate', self.DEFAULT_INPUT_ITERATE)
        self.INPUT_HANDLER_JSON_OUTPUT = handles.get('json_output', handles.get('json_mode', self.DEFAULT_INPUT_JSON_OUTPUT))
        self.INPUT_HANDLER_SCHEMA = handles.get('schema', self.DEFAULT_INPUT_SCHEMA)
        # Output handles
        self.OUTPUT_HANDLE_CONTENT = handles.get('output_content', handles.get('streaming', self.DEFAULT_OUTPUT_CONTENT))
        self.OUTPUT_HANDLE_GENERATED = handles.get('output_generated', handles.get('generated', self.DEFAULT_OUTPUT_GENERATED))
        self.OUTPUT_HANDLE_TOOL_CALLS = handles.get('output_tool_calls', self.DEFAULT_OUTPUT_TOOL_CALLS)
        self.OUTPUT_HANDLE_STRUCTURED = handles.get('output_structured', self.DEFAULT_OUTPUT_STRUCTURED)
        self.OUTPUT_HANDLE_REASONING = handles.get('output_reasoning', self.DEFAULT_OUTPUT_REASONING)
        # Routed by the executor to the run's 'reasoning' events, as the
        # content handle is to its 'content' events.
        self.OUTPUT_HANDLE_REASONING_STREAM = handles.get('output_reasoning_stream',
                                                          self.DEFAULT_OUTPUT_REASONING_STREAM)
        # Tool input handle prefix (configurable via JSON data.handles.tool_prefix)
        self.INPUT_TOOL_PREFIX = handles.get('tool_prefix', self.DEFAULT_INPUT_TOOL_PREFIX)
        self._default_iterate = getattr(data, 'iterate', False)
        self._default_stream = data.stream
        self._default_json_output = data.json_output
        self._default_temperature = data.temperature
        self._default_top_p = data.top_p
        self._default_max_tokens = data.max_tokens
        self._default_reasoning_effort = data.reasoning_effort
        self._default_reasoning_budget = data.reasoning_budget_tokens
        self._structured_output = data.structured_output
        self._base_extra_data = dict(data.extra_data or {})
        self._agent_config = data.agent_config
        self._tool_service = tool_service
        self._tool_manifest = data.tool_manifest
        self.messaging = data.messaging.model_copy(deep=True) if data.messaging else None
        # History written on this node (data.history_messages), used when no chat
        # is wired; build() gives the run's history only to chat nodes.
        self._history_messages = data.history_messages or []
        # The budget of that history (no-chat path)
        self._max_messages = data.max_messages
        self._max_input_tokens = data.max_input_tokens
        self._truncation_strategy = data.truncation_strategy
        # allow re-execution inside Loop when requested
        self.iterate = self._default_iterate
        self.stream = self._default_stream
        self.json_output = self._default_json_output
        self.extra_data = dict(self._base_extra_data)
        self.generated = ''
        self._skills_source_node_id = None
        self._skills_source_node_ids = ()
        self._skills_bundle = None
        self._skills_request_guard = None
        self._skills_relay = None
        # Per invocation: the reasoning of each provider response and the
        # provider records of the non-streamed responses.
        self._reasoning_parts: list[str] = []
        self._provider_extra: dict = {}
        # Structured output of the current attempt (see process and _attempt).
        self._last_structured_request: Optional[dict] = None
        self._structured_fallback: Optional[dict] = None
        self._structured_record: Optional[dict] = None
        if (not isinstance(self.INPUT_HANDLER_SKILLS, str) or not self.INPUT_HANDLER_SKILLS
                or self.INPUT_HANDLER_SKILLS.startswith(self.INPUT_TOOL_PREFIX)
                or self.INPUT_HANDLER_SKILLS in {self.INPUT_HANDLER_CHAT, self.INPUT_HANDLER_CLIENT_PROVIDER,
                    self.INPUT_HANDLER_USER_MESSAGE, self.INPUT_HANDLER_SYSTEM_CONTEXT,
                    self.INPUT_HANDLER_TEMPERATURE, self.INPUT_HANDLER_TOP_P, self.INPUT_HANDLER_MAX_TOKENS,
                    self.INPUT_HANDLER_REASONING_EFFORT, self.INPUT_HANDLER_STREAM, self.INPUT_HANDLER_ITERATE,
                    self.INPUT_HANDLER_JSON_OUTPUT, self.INPUT_HANDLER_SCHEMA}):
            raise ValueError('SKILLS_CONNECTION_INVALID: Skills input alias conflicts with another port')

    def _resolve_runtime_value(self, handle: str, default, value_type: str):
        if input_has_value(self.inputs, handle):
            return coerce_primitive_by_type(self.inputs[handle], value_type, field_name=handle)
        return default

    def _build_runtime_extra_data(self) -> dict:
        extra_data = dict(self._base_extra_data)
        has_temperature_input = input_has_value(self.inputs, self.INPUT_HANDLER_TEMPERATURE)
        has_top_p_input = input_has_value(self.inputs, self.INPUT_HANDLER_TOP_P)
        has_max_tokens_input = input_has_value(self.inputs, self.INPUT_HANDLER_MAX_TOKENS)
        runtime_temperature = self._resolve_runtime_value(self.INPUT_HANDLER_TEMPERATURE, self._default_temperature, 'float')
        runtime_top_p = self._resolve_runtime_value(self.INPUT_HANDLER_TOP_P, self._default_top_p, 'float')
        runtime_max_tokens = self._resolve_runtime_value(self.INPUT_HANDLER_MAX_TOKENS, self._default_max_tokens, 'int')

        if has_temperature_input:
            extra_data['temperature'] = runtime_temperature
        elif 'temperature' not in extra_data and runtime_temperature is not None:
            extra_data['temperature'] = runtime_temperature

        if has_top_p_input:
            extra_data['top_p'] = runtime_top_p
        elif 'top_p' not in extra_data and runtime_top_p is not None:
            extra_data['top_p'] = runtime_top_p

        if has_max_tokens_input:
            extra_data['max_tokens'] = runtime_max_tokens
        elif 'max_tokens' not in extra_data and runtime_max_tokens is not None:
            extra_data['max_tokens'] = runtime_max_tokens

        # A connected input overrides the explicit node field, which overrides
        # legacy extra_data. Rebuild each invocation so loops cannot leak values.
        # The explicit settings become magic-llm's ``reasoning_config``, which
        # each engine maps to its own request knob (or refuses before any
        # request). A legacy raw ``reasoning_effort`` stays a provider kwarg.
        explicit_effort = (input_has_value(self.inputs, self.INPUT_HANDLER_REASONING_EFFORT)
                           or self._default_reasoning_effort is not None)
        if input_has_value(self.inputs, self.INPUT_HANDLER_REASONING_EFFORT):
            effort = normalize_reasoning_effort(self.inputs[self.INPUT_HANDLER_REASONING_EFFORT])
        else:
            effort = self._default_reasoning_effort
        if explicit_effort:
            extra_data.pop('reasoning_effort', None)
        elif 'reasoning_effort' in extra_data:
            legacy = normalize_reasoning_effort(extra_data['reasoning_effort'])
            if legacy is None:
                extra_data.pop('reasoning_effort')
            else:
                extra_data['reasoning_effort'] = legacy
        config = {key: value for key, value in (('effort', effort), ('budget_tokens', self._default_reasoning_budget))
                  if value is not None}
        if config:
            base = extra_data.get('reasoning_config')
            extra_data['reasoning_config'] = {**(dict(base) if isinstance(base, dict) else {}), **config}

        if explicit_effort:
            # The explicit graph setting also overrides a legacy nested effort.
            # Keep summary and other provider options, without mutating the graph.
            if isinstance(extra_data.get('reasoning'), dict):
                reasoning = dict(extra_data['reasoning'])
                reasoning.pop('effort', None)
                if reasoning:
                    extra_data['reasoning'] = reasoning
                else:
                    extra_data.pop('reasoning')

        return extra_data

    def _structured_request(self) -> Optional[dict]:
        """The ``structured_output`` request option of this invocation, or None.

        The schema input wins over ``structured_output.schema``; connecting it
        alone turns structured output on with the default name and strictness.
        Without either, a ``structured_output`` in extra_data is used as given.
        """
        from magic_llm import StructuredOutput
        from magic_llm.exception.ChatException import RequestOptionsError
        from magic_agents.models.factory.Nodes.LlmNodeModel import StructuredOutputConfig
        schema = self.inputs.get(self.INPUT_HANDLER_SCHEMA) if input_has_value(self.inputs, self.INPUT_HANDLER_SCHEMA) else None
        if isinstance(schema, str):
            try:
                schema = json.loads(schema)
            except json.JSONDecodeError:
                raise RequestOptionsError('The schema input must be a JSON Schema object, got text that is not JSON') from None
        if schema is not None and not isinstance(schema, dict):
            raise RequestOptionsError(f'The schema input must be a JSON Schema object, got {type(schema).__name__}')
        config = self._structured_output
        if config is None and schema is None:
            legacy = self.extra_data.get('structured_output')
            return StructuredOutput.coerce(legacy).to_dict() if legacy is not None else None
        request = (config or StructuredOutputConfig()).request(schema)
        if request['schema'] is None:
            raise RequestOptionsError('structured_output needs a schema: set structured_output.schema '
                                      'or connect the schema input')
        return StructuredOutput.coerce(request).to_dict()

    def _agent_loop_options(self, chat: Optional[ModelChat] = None) -> dict:
        """Build execution objects from JSON without leaking limits to providers."""
        options = dict(self.extra_data)
        # magic-llm offers its todowrite/todoread tools unless told otherwise;
        # here they are an explicit agent_config option, off by default.
        options['builtin_todo_tools'] = bool(self._agent_config is not None and self._agent_config.builtin_todo_tools)
        if chat is not None and chat.messages and chat.messages[-1].get('role') == 'tool':
            # Continue the existing assistant/tool exchange without moving the
            # earlier user turn after its result. The system prompt (including
            # manifest) is supplied separately by the caller.
            # The conversation within its budgets (ModelChat.get_messages), as
            # the loop's other inputs are (agent_loop_inputs).
            from copy import deepcopy
            initial_chat = ModelChat()
            initial_chat.messages = deepcopy([m for m in chat.get_messages() if m.get('role') != 'system'])
            options['initial_chat'] = initial_chat
        if self._agent_config is not None:
            from magic_llm.agent.types import AgentBudget

            config = self._agent_config
            options.update(
                budget=AgentBudget(
                    max_iterations=config.max_iterations,
                    wall_clock_timeout=config.wall_clock_timeout,
                ),
                deduplicate=config.deduplicate,
                tool_executor_options={
                    'per_tool_timeout': config.per_tool_timeout,
                    'max_parallel_tools': config.max_parallel_tools,
                    'max_content_size': config.max_output_chars,
                    'enable_dedup': config.deduplicate,
                },
            )
            # These legacy extra_data keys must not override the explicit
            # configuration or accidentally become provider request parameters.
            for key in ('max_iterations', 'wall_clock_timeout', 'per_tool_timeout',
                        'max_parallel_tools', 'max_output_chars'):
                options.pop(key, None)
        if self._skills_request_guard is not None:
            from magic_agents.skills import safe_loader_result
            options['request_guard'] = self._skills_request_guard
            options['tool_result_observer'] = safe_loader_result
        return options

    def _receive_skills_delivery(self, packet):
        """Legacy/loop routing retains each distinct source instead of overwriting."""
        from magic_agents.skills import SkillPromptBundle
        previous = self.inputs.get(self.INPUT_HANDLER_SKILLS)
        values = list(previous) if isinstance(previous, (list, tuple)) else ([] if previous is None else [previous])
        if isinstance(packet, SkillPromptBundle):
            values = [value for value in values if not isinstance(value, SkillPromptBundle)
                      or value.source_node_id != packet.source_node_id]
        values.append(packet)
        self.inputs[self.INPUT_HANDLER_SKILLS] = values[0] if len(values) == 1 else tuple(values)

    def _prepare_skills(self):
        from magic_agents.skills import SkillPromptBundle, SkillsCatalogError, merge_skill_bundles
        from magic_agents.hooks.invocation_control import OperationFailure
        self._skills_request_guard = None
        self._skills_relay = None
        self._skills_bundle = None
        value = self.inputs.get(self.INPUT_HANDLER_SKILLS)
        expected = self._skills_source_node_ids or ((self._skills_source_node_id,) if self._skills_source_node_id else ())
        if not expected and self.INPUT_HANDLER_SKILLS not in self.inputs:
            return False
        bundles = tuple(value) if isinstance(value, (tuple, list)) else (value,)
        if not bundles or any(not isinstance(bundle, SkillPromptBundle) for bundle in bundles):
            raise OperationFailure('SKILLS_SOURCE_FAILED', 'Connected Skills sources did not deliver valid bundles')
        by_source = {bundle.source_node_id: bundle for bundle in bundles}
        if len(by_source) != len(bundles) or (expected and set(by_source) != set(expected)):
            raise OperationFailure('SKILLS_SOURCE_FAILED', 'Every connected Skills source must deliver exactly once')
        ordered = tuple(by_source[source] for source in expected) if expected else bundles
        try:
            self._skills_bundle = merge_skill_bundles(ordered)
        except SkillsCatalogError as error:
            raise OperationFailure(error.code, error.message) from None
        return bool(self._skills_bundle.skills)

    @staticmethod
    def _choice_excludes_tool(choice: Any, name: str) -> Optional[str]:
        """Why ``tool_choice`` keeps the model from calling tool ``name``, or None.

        ``auto``, ``required``/``any`` (some tool, the model picks) and a choice
        naming ``name`` leave it callable. On a model that rejects forced tool
        use magic-llm sends ``auto`` instead and reports it in
        ``request_adjustments``; that changes nothing here. ``none`` and a
        choice naming another tool rule it out on every model.
        """
        if choice is None:
            return None
        kind = choice.get('type') if isinstance(choice, dict) else choice
        if kind in ('auto', 'required', 'any'):
            return None
        if kind == 'none':
            return "tool_choice 'none' allows no tool call"
        if isinstance(choice, dict):
            # OpenAI {"type": "function", "function": {"name"}}; Anthropic {"type": "tool", "name"}.
            function = choice.get('function')
            forced = function.get('name') if isinstance(function, dict) else choice.get('name')
            if forced == name:
                return None
            if isinstance(forced, str) and forced:
                return f"tool_choice forces the tool {forced!r}"
        return f"tool_choice {choice!r} is not auto, required, any or a choice naming it"

    def _install_skills(self, client, chat, schemas, functions, subagent_bundle):
        from copy import deepcopy
        from magic_agents.skills import (SKILLS_TOOL_NAME, SKILLS_TOOL_SCHEMA, create_skills_loader, create_request_guard)
        from magic_agents.hooks.invocation_control import OperationFailure
        bundle = self._skills_bundle
        if not bundle or not bundle.skills:
            return
        if self._has_schema_only_tools(schemas, functions):
            raise OperationFailure('SKILLS_TOOL_CONFLICT', 'Skills loader cannot be combined with schema-only client tools')
        names = {self._extract_tool_name(schema) or getattr(schema, '__name__', '')
                 for schema in [*schemas, *getattr(subagent_bundle, 'tool_schemas', [])]} | set(functions)
        registered_names = client.registered_tool_names() if callable(getattr(client, 'registered_tool_names', None)) else frozenset()
        if SKILLS_TOOL_NAME in names or SKILLS_TOOL_NAME in registered_names:
            raise OperationFailure('SKILLS_TOOL_CONFLICT', 'The skills_load tool name is reserved')
        choice = self.extra_data.get('tool_choice', getattr(client.llm, 'kwargs', {}).get('tool_choice'))
        conflict = self._choice_excludes_tool(choice, SKILLS_TOOL_NAME)
        if conflict:
            raise OperationFailure('SKILLS_TOOL_CONFLICT',
                                   f'Skills need the model to be able to call {SKILLS_TOOL_NAME}; {conflict}')
        engine = getattr(client.llm, 'engine', None) or getattr(client.llm, 'engine_name', None)
        if engine not in {'openai', 'google', 'anthropic'}:
            raise OperationFailure('SKILLS_PROVIDER_UNSUPPORTED', 'Selected provider has no supported Skills tool replay path')
        method = 'run_agent_stream_async' if self.stream else 'run_agent_async'
        if not callable(getattr(client, method, None)) or not callable(getattr(client, 'tool_content_limit', None)):
            raise OperationFailure('SKILLS_CONTRACT_UNSUPPORTED', 'Skills requires current async loop and complete-output APIs')
        options = self._agent_loop_options(chat)
        limit = client.tool_content_limit(SKILLS_TOOL_NAME, tool_executor_options=options.get('tool_executor_options'))
        loader = create_skills_loader(bundle, limit)
        systems = [message.get('content') for message in chat.messages if message.get('role') == 'system']
        text = '\n\n'.join(item if isinstance(item, str) else json.dumps(item, default=str) for item in systems if item)
        chat.messages = [{'role': 'system', 'content': (text + '\n\n' + bundle.catalog()).strip()}] + [
            message for message in chat.messages if message.get('role') != 'system']
        schemas.append(deepcopy(SKILLS_TOOL_SCHEMA))
        functions[SKILLS_TOOL_NAME] = loader
        self._skills_request_guard = create_request_guard(self._max_input_tokens, source_node_id=bundle.source_node_id, source_node_ids=bundle.ordered_source_ids)

    def _drain_tool_call_events(self, relay):
        """The loop's tool events not yet emitted, in the order they happened (a failed loop's too).

        A turn's ``TOOL_CALL`` events, then what its tools reported while they
        ran (``TOOL_USAGE``, ``HOOK_RESULT``), then its ``TOOL_RESULT`` events.
        """
        for event in relay.get_collected_tool_data_for_yield():
            if event['type'] == 'event':
                yield event['event']
                continue
            content = {
                'event_type': 'TOOL_CALL' if event['type'] == 'tool_call' else 'TOOL_RESULT',
                'node_id': self.node_id,
                'data': event['data'],
            }
            if event.get('error_code'):
                # The code of a failure a tool graph declared (an error end):
                # next to the result entry, which keeps its own fields.
                content['error_code'] = event['error_code']
            yield {'type': 'debug', 'content': content}

    def _drain_tool_events(self, functions: dict):
        """Forward accounting from buffered tools without publishing child text."""
        seen = set()
        for function in functions.values():
            if id(function) in seen:
                continue
            seen.add(id(function))
            drain = getattr(function, 'drain_events', None)
            if not callable(drain):
                continue
            for event in drain() or []:
                if isinstance(event, dict) and event.get('type') == 'tool_failure':
                    # The code of a tool call's declared failure; the relay puts it on its TOOL_RESULT.
                    yield event
                elif isinstance(event, dict) and event.get('type') == 'hook_result':
                    yield {'type': 'debug', 'content': {'event_type': 'HOOK_RESULT',
                           'node_id': self.node_id, 'data': event}}
                elif isinstance(event, dict) and event.get('type') == 'tool_usage':
                    yield {
                        'type': 'debug',
                        'content': {
                            'event_type': 'TOOL_USAGE',
                            'node_id': self.node_id,
                            'data': event,
                        },
                    }

    def _loop_relay(self, client, client_tool_names, tool_functions):
        """The HookRelay of an agent-loop run: it keeps the tool events in the order they happen.

        What the tools report while they run is taken when their results
        arrive, so it lands between the calls and the results.
        """
        relay = self._create_hook_relay(client=client)
        relay.client_tool_names = client_tool_names
        relay.collect_tool_side_events = lambda: list(self._drain_tool_events(tool_functions))
        return relay

    def _drain_loop_events(self, relay, tool_functions):
        """Every tool event of the loop not yet emitted: the relay's, in order, then any tool's leftovers."""
        yield from self._drain_tool_call_events(relay)
        for event in self._drain_tool_events(tool_functions):
            if event.get('type') != 'tool_failure':
                yield event

    @staticmethod
    def _loop_answer(relay) -> Optional[str]:
        """The loop's answer: the final turn's text, or the last turn's when the run stopped at
        calls the caller runs. None when no turn finished."""
        response = relay.final_response if relay.final_response is not None else relay.last_response
        return None if response is None else (getattr(response, 'content', None) or '')

    async def _collect_tools(self) -> tuple[list, dict, dict[str, str]]:
        """Collect all tool definitions from tool-prefixed input handles.

        Scans self.inputs for keys starting with the tool prefix.
        Returns a tuple of (tools_schemas, tool_functions, mcp_instructions):
          - tools_schemas: list of OpenAI-compatible tool definition dicts
          - tool_functions: dict mapping tool name -> callable executor
          - mcp_instructions: dict mapping MCP server key -> server.instructions text

        For objects conforming to the ToolProvider protocol, extracts
        both tool_schema and tool_callable. For plain callables, uses
        normalize_openai_tools for schema extraction. For plain dicts,
        uses them as-is (schema-only, no executor).

        Extended to support MCPToolBundle (multi-tool) inputs from MCP nodes:
          - MCPToolBundle.tool_schemas[] -> extend schema list
          - MCPToolBundle.tool_functions{} -> merge into functions dict
          - Collision detection raises ToolNameCollisionError
          - MCP server.instructions collected for tool manifest

        Task subagents are loaded via MagicLLM.load_subagents() in process(),
        not collected here. magic-llm owns all subagent architecture.
        """
        tools_schemas = []
        tool_functions = {}
        mcp_instructions: dict[str, str] = {}
        # Executed tools whose calls wait for approval (their node's data.approval), by name.
        self._tool_approvals = {}
        seen: dict[str, tuple[Any, str]] = {}
        schema_only_names: set[str] = set()
        callable_names: set[str] = set()

        def register(name: str | None, identity: Any, source: str) -> bool:
            if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", name):
                raise ValueError(f"NodeLLM:{self.node_id} invalid tool name from {source}: {name!r}")
            if name in seen:
                previous_identity, previous_source = seen[name]
                if previous_identity == identity:
                    return False  # The same provider connected twice is one tool.
                raise ToolNameCollisionError(tool_name=name, source_nodes=[previous_source, source])
            seen[name] = (identity, source)
            return True

        def tag(function: Any, attribute: str, source: str) -> None:
            # Bound methods/builtins need not support arbitrary attributes.
            if not hasattr(function, attribute):
                try:
                    setattr(function, attribute, source)
                except (AttributeError, TypeError):
                    pass

        def add(value: Any, source: str) -> None:
            if value is None:
                return
            if isinstance(value, (list, tuple)):
                # collect-many edges deliver a list on one tool input handle.
                for index, item in enumerate(value):
                    add(item, f"{source}[{index}]")
                return
            if hasattr(value, 'tool_schemas') and hasattr(value, 'tool_functions'):
                bundle_source = getattr(value, 'node_id', None) or source
                for index, schema in enumerate(value.tool_schemas):
                    name = NodeLLM._extract_tool_name(schema)
                    function = value.tool_functions.get(name)
                    if not callable(function):
                        raise ValueError(f"NodeLLM:{self.node_id} bundle tool {name!r} has no callable")
                    if register(name, (id(value), index), bundle_source):
                        tools_schemas.append(schema)
                        control = getattr(self, '_invocation_control', None)
                        tool_functions[name] = control.wrap_tool(function, self, source.split('[')[0], getattr(self, '_invocation_chat_log', None)) if control else function
                        callable_names.add(name)
                        tag(function, '_mcp_node_id', bundle_source)
                if getattr(value, 'server_instructions', None):
                    server_key = getattr(value, 'server_key', None) or bundle_source
                    mcp_instructions[server_key] = value.server_instructions
                return
            if hasattr(value, 'tool_schema') and hasattr(value, 'tool_callable'):
                schema, function = value.tool_schema, value.tool_callable
                name = NodeLLM._extract_tool_name(schema)
                if function is not None and not callable(function):
                    raise ValueError(f"NodeLLM:{self.node_id} tool {name!r} executor is not callable")
                origin = getattr(function, '_source_node_id', None) or source
                if register(name, id(value), origin):
                    tools_schemas.append(schema)
                    if function is None:
                        schema_only_names.add(name)
                    else:
                        # Public schema identity, not implementation __name__,
                        # determines which callable the model actually invokes.
                        control = getattr(self, '_invocation_control', None)
                        tool_functions[name] = control.wrap_tool(function, self, source.split('[')[0], getattr(self, '_invocation_chat_log', None)) if control else function
                        callable_names.add(name)
                        tag(function, '_source_node_id', source)
                        if getattr(value, '_tool_approval', None) is not None:
                            self._tool_approvals[name] = value._tool_approval
                return
            if callable(value) and not isinstance(value, dict):
                name = getattr(value, '__name__', None)
                if register(name, id(value), source):
                    tools_schemas.append(value)
                    control = getattr(self, '_invocation_control', None)
                    tool_functions[name] = control.wrap_tool(value, self, source.split('[')[0], getattr(self, '_invocation_chat_log', None)) if control else value
                    callable_names.add(name)
                    tag(value, '_source_node_id', self.node_id)
                    if getattr(value, '_tool_approval', None) is not None:
                        self._tool_approvals[name] = value._tool_approval
                return
            if isinstance(value, dict):
                name = NodeLLM._extract_tool_name(value)
                if register(name, id(value), source):
                    tools_schemas.append(value)
                    schema_only_names.add(name)
                return
            raise ValueError(f"NodeLLM:{self.node_id} unsupported tool input at {source}: {type(value).__name__}")

        for handle_name, value in sorted(self.inputs.items()):
            if handle_name.startswith(self.INPUT_TOOL_PREFIX):
                add(value, handle_name)

        # Schema-only and executed tools may share one llm: the executed ones
        # run in the agent loop, a schema-only call ends the run with the
        # pending calls on the tool-calls output (see _ClientCallStop).
        return tools_schemas, tool_functions, mcp_instructions

    def _tools_connected(self) -> bool:
        """Whether an edge delivered to the tools input (an empty list counts)."""
        return any(handle.startswith(self.INPUT_TOOL_PREFIX) for handle in self.inputs)

    def _schema_only_names(self, tools_schemas: list, tool_functions: dict) -> frozenset:
        """Names of the connected tools the caller runs (definitions without an executor)."""
        return frozenset(name for schema in tools_schemas if isinstance(schema, dict)
                         and (name := self._extract_tool_name(schema)) and name not in tool_functions)

    def _has_schema_only_tools(self, tools_schemas: list, tool_functions: dict) -> bool:
        return bool(self._schema_only_names(tools_schemas, tool_functions))

    @staticmethod
    def _extract_tool_name(schema: Any) -> str | None:
        if not isinstance(schema, dict):
            return None
        function = schema.get("function")
        if not isinstance(function, dict):
            return None
        name = function.get("name")
        return name if isinstance(name, str) and name else None

    def _to_provider_payload(self, value: Any) -> Any:
        if hasattr(value, "model_dump"):
            return value.model_dump(exclude_none=True)
        if isinstance(value, dict):
            return value
        return value

    def _normalize_non_stream_tool_calls(self, intention: Any) -> list:
        calls = getattr(intention, 'tool_calls', None)
        if calls:
            return [self._to_provider_payload(call) for call in calls]
        for choice in getattr(intention, 'choices', []) or []:
            message = getattr(choice, 'message', None)
            calls = getattr(message, 'tool_calls', None) if message is not None else None
            if calls:
                return [self._to_provider_payload(call) for call in calls]
        return []

    def _normalize_stream_tool_calls(self, chunk: Any) -> list:
        choices = getattr(chunk, 'choices', None) or []
        if not choices:
            return []
        choice = choices[0]
        delta = getattr(choice, 'delta', None)
        calls = getattr(delta, 'tool_calls', None) if delta is not None else None
        if not calls:
            calls = getattr(choice, 'tool_calls', None)
        return [self._to_provider_payload(call) for call in (calls or [])]

    def _accumulate_stream_tool_calls(self, accumulator: dict[int, dict], chunk: Any) -> None:
        """Merge OpenAI-compatible streaming tool-call deltas by index."""
        for fallback_index, raw_call in enumerate(self._normalize_stream_tool_calls(chunk)):
            if not isinstance(raw_call, dict):
                continue

            raw_index = raw_call.get("index")
            try:
                call_index = int(raw_index) if raw_index is not None else fallback_index
            except (TypeError, ValueError):
                call_index = fallback_index

            call = accumulator.setdefault(call_index, {})
            if raw_index is not None:
                call["index"] = call_index

            for key in ("id", "type"):
                value = raw_call.get(key)
                if value is not None:
                    call[key] = value

            for key, value in raw_call.items():
                if key in {"index", "id", "type", "function"} or value is None:
                    continue
                call[key] = value

            raw_function = raw_call.get("function")
            if not isinstance(raw_function, dict):
                continue

            function = call.setdefault("function", {})
            for key, value in raw_function.items():
                if value is None:
                    continue
                if key == "arguments":
                    if isinstance(value, str):
                        function["arguments"] = f"{function.get('arguments', '')}{value}"
                    else:
                        function["arguments"] = value
                else:
                    function[key] = value

    def _finalize_stream_tool_calls(self, accumulator: dict[int, dict]) -> list:
        tool_calls: list[dict] = []
        for call_index in sorted(accumulator):
            call = accumulator[call_index]
            function = call.get("function") if isinstance(call.get("function"), dict) else {}
            has_payload = bool(call.get("id") or function.get("name") or function.get("arguments") is not None)
            if has_payload:
                tool_calls.append(call)
        return tool_calls

    def _schema_only_tool_call_envelope(self, tool_calls: list, messages: Optional[list] = None) -> dict:
        """The calls the caller runs, as the tool-calls output carries them.

        ``messages`` (OpenAI format) is what the caller adds to the history
        before its ``role: tool`` results: every assistant turn of this run
        and the results of the calls it executed. Empty when nothing is pending.
        """
        if messages is None:
            messages = [_assistant_call_message(self.generated, tool_calls)] if tool_calls else []
        return {
            "execution": "client",
            "source": "schema_only",
            "node_id": self.node_id,
            "tool_calls": tool_calls,
            "messages": messages,
        }

    def _emit_schema_only_tool_call_debug(self, envelope: dict) -> dict:
        return {
            'type': 'debug',
            'content': {
                'event_type': 'TOOL_CALL',
                'node_id': self.node_id,
                'data': envelope,
            },
        }

    def _warn_unsupported_engine(self, client) -> None:
        """Log a warning if the configured engine does not support tools.
        
        NOTE: This is a warning ONLY — not a RuntimeError. The system does NOT
        implement broad strict provider/engine pre-validation based on fragile
        unsupported lists. If a provider fails at runtime due to tool
        incompatibility, the real runtime error from the provider API surfaces
        with context.
        """
        engine = getattr(client.llm, 'engine_name', '') or getattr(client, 'engine', '')
        engine_lower = (engine or '').lower()
        for unsupported in self._UNSUPPORTED_ENGINES:
            if unsupported in engine_lower:
                logger.warning(
                    "NodeLLM:%s engine '%s' has no function-calling support based on project records — "
                    "tools will be passed in the schema but may not be invocable by this provider. "
                    "If you encounter issues, switch to an OpenAI-compatible provider.",
                    self.node_id, engine
                )
                break
    
    async def _load_subagents_if_enabled(self, client: MagicLLM) -> "SubagentBundle":
        """Load task subagents via magic-llm unified API if feature enabled.
        
        ARCHITECTURE (Option 1 stricter boundary):
        - magic-llm owns ALL subagent architecture
        - magic-agents passes manifest_dir and code_registry
        - load_subagents() handles discovery → registration internally
        
        Args:
            client: MagicLLM instance with load_subagents() method
            
        Returns:
            SubagentBundle with tool schemas for agent loop injection
        """
        from magic_llm.agent.bundle import SubagentBundle
        from magic_agents.agt_flow import is_task_subagents_enabled, get_code_registry
        from pathlib import Path
        
        # Check application-level feature flag
        if not is_task_subagents_enabled():
            logger.debug("NodeLLM:%s task subagents feature disabled", self.node_id)
            return SubagentBundle()
        
        # Check if client has load_subagents() (requires magic-llm 0.1.28+)
        if not hasattr(client, 'load_subagents'):
            logger.warning(
                "NodeLLM:%s task subagents enabled but magic-llm lacks load_subagents() "
                "— upgrade magic-llm to version 0.1.28 or higher.",
                self.node_id
            )
            return SubagentBundle()
        
        # Default manifest directory (can be overridden in future)
        manifest_dir = Path("subagents")
        
        # Get application-level code registry
        code_registry = get_code_registry()
        
        # Reset depth counters for new execution (magic-llm handles internally)
        if hasattr(client, 'reset_depths'):
            client.reset_depths()
        
        # Call magic-llm unified API
        bundle = await client.load_subagents(manifest_dir, code_registry)
        
        if bundle.registered_count > 0:
            logger.info(
                "NodeLLM:%s loaded %d task subagents via MagicLLM.load_subagents()",
                self.node_id,
                bundle.registered_count
            )
        
        return bundle

    def _build_tool_manifest(
        self,
        tools_schemas: list[dict],
        tool_functions: dict,
        subagent_bundle: Optional["SubagentBundle"] = None,
        mcp_instructions: Optional[dict[str, str]] = None,
    ) -> str:
        """Generate structured markdown tool manifest for the system prompt.

        Lists all available tools with their actual callable names, descriptions,
        parameters, and source node IDs. Includes separate sections for subagent
        tools and MCP usage guidance when available.

        The manifest is informational context for the LLM. It does NOT replace
        or duplicate the provider API ``tools`` parameter — the ``tools_schemas``
        list continues to be passed as the provider API parameter.

        Sent only when the node declares ``tool_manifest: true``. The whole
        manifest is sent: nothing is cut.

        Args:
            tools_schemas: List of OpenAI-compatible tool definition dicts.
            tool_functions: Dict mapping tool name -> callable executor.
            subagent_bundle: Optional SubagentBundle with subagent schemas.
            mcp_instructions: Optional dict mapping MCP server key -> instructions text.

        Returns:
            Markdown manifest string (empty if no tools).
        """
        lines = []

        # Section 1: Available Tools (graph tools)
        has_graph_tools = bool(tools_schemas)
        if has_graph_tools:
            lines.append("## Available Tools")
            lines.append("")
            for schema in tools_schemas:
                func = schema.get("function", {})
                name = func.get("name", "unknown")
                desc = func.get("description", "")
                params = func.get("parameters", {})

                # Get source node ID from tool_functions if available
                callable_obj = tool_functions.get(name)
                source_id = ""
                if callable_obj is not None:
                    source_id = getattr(callable_obj, '_source_node_id', '') or getattr(callable_obj, '_mcp_node_id', '')

                lines.append(f"### Tool: {name}")
                if desc:
                    lines.append(f"- **Description**: {desc}")
                if params:
                    props = params.get("properties", {})
                    if props:
                        param_str = ", ".join(
                            f"`{pname}` ({pinfo.get('type', 'any')})"
                            for pname, pinfo in props.items()
                        )
                        lines.append(f"- **Parameters**: {param_str}")
                if source_id:
                    lines.append(f"- **Source**: `{source_id}`")
                lines.append("")

        # Section 2: Subagent Tools
        has_subagent_tools = (
            subagent_bundle is not None
            and subagent_bundle.registered_count > 0
            and subagent_bundle.tool_schemas
        )
        if has_subagent_tools:
            lines.append("## Subagent Tools")
            lines.append("")
            for schema in subagent_bundle.tool_schemas:
                func = schema.get("function", {})
                name = func.get("name", "unknown")
                desc = func.get("description", "")
                params = func.get("parameters", {})

                lines.append(f"- **{name}**")
                if desc:
                    lines.append(f"  - Description: {desc}")
                if params:
                    props = params.get("properties", {})
                    if props:
                        param_str = ", ".join(
                            f"`{pname}` ({pinfo.get('type', 'any')})"
                            for pname, pinfo in props.items()
                        )
                        lines.append(f"  - Parameters: {param_str}")
                lines.append("")

        # Section 3: MCP Usage Guidance
        if mcp_instructions:
            lines.append("## Usage Guidance")
            lines.append("")
            for server_key, instructions_text in mcp_instructions.items():
                lines.append(f"### MCP Server: {server_key}")
                lines.append(instructions_text)
                lines.append("")

        return "\n".join(lines).strip()

    def _create_hook_relay(self, client: Any = None) -> Any:
        """Create a HookRelay for tool call/result collection.

        When hooks are registered (self._hooks set by Node.__call__), creates
        a HookRelay that bridges magic-agents hooks to magic-llm's AgentHooks
        Protocol and collects tool call/result data.

        When no hooks are registered, creates a standalone HookRelay collector
        that still captures on_tool_start/on_tool_complete data without
        invoking any flow hooks. This ensures the streaming tool path can
        emit TOOL_CALL/TOOL_RESULT debug events for persistence even for
        graphs without configured hooks.

        Args:
            client: Optional MagicLLM client. When provided, builds a best-effort
                llm_config dict with model, provider, streaming, and json_output
                fields for hook event propagation.

        Returns:
            HookRelay instance (always, never None).
        """
        from magic_agents.hooks.hook_relay import HookRelay

        # Build best-effort llm_config from available NodeLLM state
        llm_config: dict[str, Any] = {}
        if client is not None:
            llm_config["model"] = getattr(client.llm, 'model', '')
            llm_config["provider"] = (
                getattr(client.llm, 'engine_name', '')
                or getattr(client, 'engine', '')
            )
        llm_config["streaming"] = self.stream
        llm_config["json_output"] = self.json_output

        hooks = getattr(self, '_hooks', None)
        if hooks is not None and not hooks.is_empty():
            self._skills_relay = HookRelay(
                registry=hooks,
                node_id=self.node_id or '',
                graph_id=getattr(hooks, 'execution_id', ''),
                run_id=getattr(hooks, 'run_id', ''),
                llm_config=llm_config,
                skills_source_node_id=self._skills_bundle.source_node_id if self._skills_bundle and self._skills_bundle.skills else None,
                skills_source_node_ids=self._skills_bundle.ordered_source_ids if self._skills_bundle and self._skills_bundle.skills else (),
                skills_source_by_id=dict(self._skills_bundle.skill_sources) if self._skills_bundle else {},
                skills_available_ids=[entry.id for entry in self._skills_bundle.skills] if self._skills_bundle else [],
                timeout=30.0,  # Increased from 5s default for persistence hooks
            )

            return self._skills_relay

        self._skills_relay = HookRelay(
            node_id=self.node_id or '',
            llm_config=llm_config,
            skills_source_node_id=self._skills_bundle.source_node_id if self._skills_bundle and self._skills_bundle.skills else None,
                skills_source_node_ids=self._skills_bundle.ordered_source_ids if self._skills_bundle and self._skills_bundle.skills else (),
                skills_source_by_id=dict(self._skills_bundle.skill_sources) if self._skills_bundle else {},
            skills_available_ids=[entry.id for entry in self._skills_bundle.skills] if self._skills_bundle else [],
        )
        return self._skills_relay

    _usage_detail_outputs = staticmethod(usage_detail_outputs)

    async def process(self, chat_log):
        """One invocation. With ``structured_output.on_unsupported: "json_output"``, a
        provider path that has no structured-output mechanism (magic-llm refuses the
        request before sending it, ``PROVIDER_FEATURE_UNSUPPORTED``) is asked once
        more without it: the schema goes in a system message and the reply is
        validated against it the same way."""
        from contextlib import aclosing
        from magic_llm.exception.ChatException import UnsupportedFeatureError
        fallback = None
        while True:
            delivered = False
            try:
                # aclosing: closing this stream closes the attempt (and its provider stream) at once.
                async with aclosing(self._attempt(chat_log, fallback)) as attempt:
                    async for item in attempt:
                        delivered = delivered or (isinstance(item, dict) and item.get('type') != 'debug')
                        yield item
                return
            except UnsupportedFeatureError as error:
                fallback = None if fallback is not None or delivered else self._json_fallback_for(error)
                if fallback is None:
                    raise

    def _json_fallback_for(self, error) -> Optional[dict]:
        """The plain JSON request that replaces a refused structured-output one, or None."""
        config = self._structured_output
        request = self._last_structured_request
        if (config is None or config.on_unsupported != 'json_output' or request is None
                or not str(getattr(error, 'feature', '')).startswith('structured_output')):
            return None
        return {'request': request, 'instruction': config.instruction or STRUCTURED_OUTPUT_JSON_INSTRUCTION,
                'unsupported': {'provider': getattr(error, 'provider', None), 'feature': error.feature}}

    async def _attempt(self, chat_log, json_fallback: Optional[dict] = None):
        # ``process`` may run repeatedly inside a loop. Generated content belongs
        # to one invocation and must never bleed into the next iteration.
        from copy import deepcopy
        from magic_agents.hooks.invocation_control import OperationFailure
        from magic_agents.skills import strip_ephemeral_skills_history
        coordination = getattr(chat_log, "coordination", None)
        skills_active = await coordination.prepare_skills(self) if coordination is not None else self._prepare_skills()
        history_messages = strip_ephemeral_skills_history(self._history_messages)
        self.generated = ''
        self.stream = self._resolve_runtime_value(self.INPUT_HANDLER_STREAM, self._default_stream, 'bool')
        self.iterate = self._resolve_runtime_value(self.INPUT_HANDLER_ITERATE, self._default_iterate, 'bool')
        self.json_output = self._resolve_runtime_value(self.INPUT_HANDLER_JSON_OUTPUT, self._default_json_output, 'bool')
        self.extra_data = self._build_runtime_extra_data()
        self._reasoning_parts = []
        self._streamed_reasoning = ''
        self._provider_extra = {}
        structured = self._structured_request()
        self._last_structured_request = structured
        # The structured request validated in plain JSON mode (no provider option).
        self._structured_fallback = json_fallback['request'] if json_fallback is not None else None
        # What the content event's extras record about structured output.
        self._structured_record = None
        if structured is not None and json_fallback is None:
            self.extra_data['structured_output'] = structured
            self._structured_record = {'path': 'native'}
        elif json_fallback is not None:
            self._structured_record = {'path': 'json_output', 'unsupported': json_fallback['unsupported']}
        params = self.inputs
        # Avoid logging full params to prevent leaking content; log keys only
        logger.debug("NodeLLM:%s inputs keys: %s", self.node_id, list(params.keys()))

        def extract_message(msg):
            """Extract string message from various input types."""
            if isinstance(msg, str):
                return msg
            if isinstance(msg, list):
                return json.dumps(msg)
            if isinstance(msg, dict):
                # From conditional: try 'value' key first, then 'content', then serialize
                if 'value' in msg:
                    return extract_message(msg['value'])
                if 'content' in msg:
                    return extract_message(msg['content'])
                return json.dumps(msg)
            return str(msg) if msg is not None else ''

        def inject_history_message(chat_obj: ModelChat, msg: dict) -> None:
            # A conversation message keeps every field it has (name, reasoning,
            # a provider's native state...): the provider adapter decides what
            # its wire takes, nothing is dropped here. Only content that is not
            # message content (a conditional's value object, a number) becomes
            # text; a tool result says whether it failed.
            message = deepcopy(msg)
            role = message.setdefault('role', 'user')
            raw_content = message.get('content', '')
            parts = (isinstance(raw_content, list) and raw_content
                     and all(isinstance(part, dict) and 'type' in part for part in raw_content))
            keeps_none = raw_content is None and role == 'assistant' and bool(message.get('tool_calls'))
            if not (isinstance(raw_content, str) or parts or keeps_none):
                message['content'] = extract_message(raw_content)
            if role == 'tool' and isinstance(message.get('tool_call_id'), str) and message['tool_call_id']:
                message['is_error'] = bool(message.get('is_error', False))
            chat_obj.messages.append(message)

        client: MagicLLM = self.get_input(self.INPUT_HANDLER_CLIENT_PROVIDER, required=True)
        coordination = getattr(chat_log, "coordination", None)
        native_options, native_executor = {}, None
        provider_options = {}
        if coordination is not None:
            coordination.validate_client(self, client)
            provider_options["provider_attempt_control"] = coordination.attempt_control(self.node_id)
        conversation = params.get(self.INPUT_HANDLER_CHAT)
        if conversation is not None and not isinstance(conversation, (list, tuple)):
            if not isinstance(getattr(conversation, 'messages', None), list):
                raise OperationFailure(
                    LLM_CHAT_INVALID,
                    f"llm node '{self.node_id}': its chat input takes a conversation (a chat node's output, "
                    f"or a list of role/content messages such as the chat input's history), "
                    f"got {type(conversation).__name__}")
            # The Chat node's ModelChat is shared by every consumer and reused
            # across loop iterations; prompts added here must stay local.
            chat = deepcopy(conversation)
            chat.messages = strip_ephemeral_skills_history(chat.messages)
            if sys_prompt := self.get_input(self.INPUT_HANDLER_SYSTEM_CONTEXT):
                chat.set_system(extract_message(sys_prompt))
            if user_prompt := self.get_input(self.INPUT_HANDLER_USER_MESSAGE):
                chat.add_user_message(extract_message(user_prompt))
        else:
            # The conversation as messages: the history written on the node, then
            # the list on the chat input (the chat input's history, a MESSAGES
            # graph input...). The node's own max_messages and max_input_tokens
            # bound the request; there is no default window.
            if conversation is not None:
                if any(not isinstance(message, dict) for message in conversation):
                    raise OperationFailure(
                        LLM_CHAT_INVALID,
                        f"llm node '{self.node_id}': every message of its chat input must be an object "
                        f"with a role")
                history_messages = history_messages + strip_ephemeral_skills_history(list(conversation))
            sys_context = params.get(self.INPUT_HANDLER_SYSTEM_CONTEXT)
            continuation = bool(history_messages) and history_messages[-1].get('role') == 'tool'
            if not params.get(self.INPUT_HANDLER_USER_MESSAGE) and not sys_context and not continuation:
                # No message and no system prompt (the route that feeds them was
                # not taken, or they are empty), and no tool results to continue
                # from: no request, and the content is empty.
                logger.debug("NodeLLM:%s no message or system prompt; no request, empty content", self.node_id)
                if self._tools_connected():
                    yield self.yield_static([], content_type=self.OUTPUT_HANDLE_TOOL_CALLS)
                yield self.yield_static('', content_type=self.OUTPUT_HANDLE_GENERATED)
                return
            # Both budgets are applied once, by ModelChat, when the request is sent;
            # the message window counts the message input too.
            chat = ModelChat(extract_message(sys_context) if sys_context else None,
                             max_input_tokens=self._max_input_tokens,
                             max_messages=self._max_messages if self._truncation_strategy != 'token_budget' else None)
            if history_messages:
                logger.debug("NodeLLM:%s adding %d history messages", self.node_id, len(history_messages))
                for msg in history_messages:
                    inject_history_message(chat, msg)
            if k := params.get(self.INPUT_HANDLER_USER_MESSAGE):
                chat.add_user_message(extract_message(k))
            turns = [message for message in chat.messages if message.get('role') != 'system']
            if not turns or turns[-1].get('role') not in ('user', 'tool'):
                # Nothing to answer: fail now, not after the consumers' input timeout.
                raise OperationFailure(
                    LLM_INPUT_MISSING,
                    f"llm node '{self.node_id}' has nothing to answer: its message input is empty and its "
                    f"conversation does not end with a user message or tool results. Connect the message, "
                    f"or (to continue a conversation or a tool call) the chat input's history to its chat input.",
                    details={'message_connected': self.INPUT_HANDLER_USER_MESSAGE in params,
                             'chat_connected': self.INPUT_HANDLER_CHAT in params,
                             'conversation_messages': len(turns)})

        # The declared order of a request (NodeChat's): system messages first (this
        # node's system input, then the conversation's in their order), then the
        # conversation, then this node's message. A chat node's output already
        # has it; a list on the chat input (or history written on the node) may not.
        chat.messages = systems_first(chat.messages)

        if json_fallback is not None:
            # Plain JSON mode: the schema is stated in a system message after the graph's own.
            leading = next((index for index, message in enumerate(chat.messages) if message.get('role') != 'system'),
                           len(chat.messages))
            chat.set_system(f"{json_fallback['instruction']}\n"
                            f"{json.dumps(json_fallback['request']['schema'], ensure_ascii=False)}", index=leading)

        def agent_loop_inputs(chat_obj: ModelChat) -> tuple[Any, str | None, list[dict]]:
            """Translate the assembled ModelChat without dropping its history."""

            if native_options.get("continuation") is not None:
                return "", None, []
            messages = list(chat_obj.get_messages())
            current_user_index = next(
                (
                    index
                    for index in range(len(messages) - 1, -1, -1)
                    if messages[index].get('role') == 'user'
                ),
                None,
            )
            user_input = (
                messages[current_user_index].get('content', '')
                if current_user_index is not None
                else extract_message(self.get_input(self.INPUT_HANDLER_USER_MESSAGE, ''))
            )
            system_parts = [
                extract_message(message.get('content', ''))
                for message in messages
                if message.get('role') == 'system'
            ]
            system_prompt = "\n\n".join(part for part in system_parts if part) or None
            extra_messages = [
                dict(message)
                for index, message in enumerate(messages)
                if message.get('role') != 'system' and index != current_user_index
            ]
            return user_input, system_prompt, extra_messages

        # Collect tools from tool-prefixed input handles
        tools_schemas, tool_functions, mcp_instructions = await self._collect_tools()
        remote = None
        if self._agent_config is not None and self._agent_config.remote_tools is not None:
            from magic_agents.remote_tools import RemoteToolPolicy
            if tool_functions or self._agent_config.builtin_todo_tools or self._tool_manifest or self._skills_bundle:
                raise ValueError('A remote tool catalog must contain only the connected function schemas')
            remote = RemoteToolPolicy(self._agent_config.remote_tools, self._tool_service,
                                      self._schema_only_names(tools_schemas, {}))
            tool_functions.update({name: remote.bind(name) for name in remote.executable})
        client_tool_names = self._schema_only_names(tools_schemas, tool_functions)
        schema_only_tools_present = bool(client_tool_names)
        
        # Load task subagents via magic-llm unified API (if feature enabled)
        # magic-llm handles discovery → registration → tool schema injection
        subagent_bundle = await self._load_subagents_if_enabled(client)
        
        # Extend schemas with subagent tool schemas if any registered
        if subagent_bundle.registered_count > 0:
            if schema_only_tools_present:
                raise ValueError(
                    f"NodeLLM:{self.node_id} cannot combine task subagents with schema-only tools (run by the "
                    "caller). Move the node_tool schemas to a separate llm node."
                )
            # Collision check: subagent tool names against existing graph tool schemas
            existing_names = {s.get("function", {}).get("name") for s in tools_schemas if "function" in s}
            for schema in subagent_bundle.tool_schemas:
                name = schema.get("function", {}).get("name")
                if name and name in existing_names:
                    raise ToolNameCollisionError(
                        tool_name=name,
                        source_nodes=["graph_tool", "subagent"]
                    )
            tools_schemas.extend(subagent_bundle.tool_schemas)
            # NOTE: tool_functions NOT merged — magic-llm routes via TaskExecutor
            # which wraps callables with safeguards (depth, timeout, semaphore)

        self._install_skills(client, chat, tools_schemas, tool_functions, subagent_bundle)
        if coordination is not None:
            if self.node_id in coordination.roles and schema_only_tools_present:
                raise ValueError("Messaging participants cannot execute schema-only client tools")
            if tool_functions or self.node_id in coordination.roles:
                native_options, native_executor = await coordination.configure_native(self, tools_schemas, tool_functions)

        if self._skills_bundle is not None:
            yield {'type': 'debug', 'content': {'event_type': 'SKILLS_AVAILABLE', 'node_id': self.node_id,
                'data': {'skills': {**self._skills_bundle.safe_summary(), 'loaded_ids': []}}}}
        agent_loop_required = (remote is not None or bool(tool_functions) or subagent_bundle.registered_count > 0
                              or coordination is not None and self.node_id in coordination.roles)
        from magic_agents.execution.llm_storage import configure_core_llm, core_generate, core_stream
        native_executor = configure_core_llm(native_options, provider_options, tool_functions,
            native_executor, agent_loop=agent_loop_required)

        if remote is not None:
            from magic_llm.agent.control import AgentControlError
            from magic_llm.agent.tool_executor import ToolExecutor
            if native_executor is None:
                native_executor = ToolExecutor()
            native_executor.propagate_errors(AgentControlError, TimeoutError)
            native_options.update(tool_policy=remote, content_separator='')
            if native_options.get('continuation') is None:
                # Preserve the original profile's context limits on every iteration.
                initial = copy.copy(chat)
                initial.messages = copy.deepcopy([m for m in chat.get_messages() if m.get('role') != 'system'])
                native_options['initial_chat'] = initial

        def loop_options():
            options = self._agent_loop_options(chat)
            options.update(native_options)
            if options.get("continuation") is not None:
                options.pop("initial_chat", None)
            return options

        if agent_loop_required and client_tool_names:
            # Executed and schema-only tools on one llm: the loop runs the
            # executed calls and stops at a turn that calls a schema-only tool.
            native_executor = _stop_on_client_calls(native_executor, client, client_tool_names,
                                                    bool(loop_options().get('deduplicate', False)))
        if agent_loop_required and self._tool_approvals:
            # Tools that declare approval: the loop stops before a turn that
            # calls one without an answer (an approval interrupt per call).
            native_executor = _gate_approvals(native_executor, client, self._tool_approvals, self.node_id,
                                              bool(loop_options().get('deduplicate', False)))
        pending_stop: Optional[ClientToolCallsPending] = None

        # Track tool calls for the handle-tool-calls output
        final_tool_calls: list = []

        if not self.stream:
            logger.info("NodeLLM:%s generating (non-stream) with model=%s", self.node_id, client.llm.model)

            if agent_loop_required:
                # Tool-enabled path: delegate to magic-llm's canonical agent loop
                self._warn_unsupported_engine(client)

                user_msg, sys_msg, extra_messages = agent_loop_inputs(chat)

                # The tool manifest, when the node declares it (tool_manifest).
                if self._tool_manifest and native_options.get("continuation") is None and (tools_schemas or (subagent_bundle and subagent_bundle.registered_count > 0)):
                    manifest = self._build_tool_manifest(
                        tools_schemas=tools_schemas,
                        tool_functions=tool_functions,
                        subagent_bundle=subagent_bundle,
                        mcp_instructions=mcp_instructions,
                    )
                    if manifest:
                        sys_msg = manifest + "\n\n" + (sys_msg or "")

                hook_relay = self._loop_relay(client, client_tool_names, tool_functions)
                try:
                    intention = await client.run_agent_async(
                        user_input=user_msg,
                        system_prompt=sys_msg,
                        tools=tools_schemas,
                        tool_functions=tool_functions,
                        hooks=hook_relay,
                        task_executor=native_executor,
                        extra_messages=extra_messages or None,
                        **loop_options()
                    )
                except ClientToolCallsPending as stop:
                    pending_stop = stop
                    hook_relay.complete_pending_turn(stop.results)
                    # The turn that called the caller's tools is the last one.
                    intention = hook_relay.last_response
                except Exception:
                    # Account for started calls and child work even when a later
                    # provider call or the parent execution budget fails. Do not
                    # yield on GeneratorExit/CancelledError during stream closure.
                    for event in self._drain_loop_events(hook_relay, tool_functions):
                        yield event
                    raise
                finally:
                    await hook_relay.flush_pending_hooks()
                # Not streamed, the loop's tool events (turn by turn, each turn's
                # calls before their results) all come before the reply.
                for event in self._drain_loop_events(hook_relay, tool_functions):
                    yield event
                self.generated = intention.content or ""
                self._reasoning_parts = list(hook_relay.reasoning_parts)
                self._provider_extra = hook_relay.provider_extra
                # Use REAL collected tool calls, not intention.tool_calls (always empty for callable-tool path)
                if hook_relay is not None and hook_relay.collected_tool_calls:
                    final_tool_calls = list(hook_relay.collected_tool_calls)
                else:
                    final_tool_calls = getattr(intention, 'tool_calls', []) or []
                # P1-NEW: _emit_llm_generation removed for HookRelay path — data parity confirmed
                # (on_llm_end from HookRelay carries model, tokens, provider_request_id)

            elif tools_schemas:
                # Schema-only tools: single generate call (LLM can reference tools but no executor)
                # === HOOK: on_llm_start (schema-only tools non-streaming path, Phase 0 R0.1) ===
                _llm_ctx = None
                if hasattr(self, '_hooks') and self._hooks is not None and not self._hooks.is_empty():
                    from magic_agents.hooks.context_factory import HookContextFactory
                    _llm_ctx = HookContextFactory.build_llm_context(
                        execution_id=getattr(self._hooks, 'execution_id', ''),
                        run_id=getattr(self._hooks, 'run_id', ''),
                        node_id=self.node_id,
                        node_type=self.node_type or '',
                        node_class=self.__class__.__name__,
                        model=client.llm.model,
                        streaming=False,
                        llm_config={
                            "model": client.llm.model,
                            "provider": getattr(client.llm, 'engine_name', ''),
                            "tools_schemas": tools_schemas,
                        },
                    )
                    await self._hooks.invoke("on_llm_start", _llm_ctx)

                self._warn_unsupported_engine(client)
                intention = await core_generate(client.llm.async_generate,
                    chat, tools=tools_schemas, **provider_options, **self.extra_data
                )
                self._record_response(intention)

                # === HOOK: on_llm_end (schema-only tools non-streaming path, Phase 0 R0.1) ===
                if _llm_ctx is not None:
                    usage = getattr(intention, 'usage', None)
                    usage_outputs = self._usage_detail_outputs(usage, response_id=getattr(intention, 'id', None))
                    finish_reason = None
                    if hasattr(intention, 'choices') and intention.choices:
                        finish_reason = intention.choices[0].finish_reason
                    _llm_ctx.outputs = {
                        "model": getattr(intention, 'model', ''),
                        "content": getattr(intention, 'content', ''),
                        "finish_reason": finish_reason,
                        **usage_outputs,
                    }
                    await self._hooks.invoke("on_llm_end", _llm_ctx)
                    # Single-call path — fire on_llm_loop_end with total_iterations: 1
                    _llm_ctx.outputs["total_iterations"] = 1
                    await self._hooks.invoke("on_llm_loop_end", _llm_ctx)

                self.generated = intention.content or ""
                final_tool_calls = self._normalize_non_stream_tool_calls(intention)
                # Phase 0: emit LLM_GENERATION for execution tree persistence
                # TODO: verify on_llm_end carries cached/reasoning/audio token fields
                # before removing _emit_llm_generation fallback (P1-NEW)
                yield self._emit_llm_generation(intention)

            else:
                # Existing path: no tools, single generation call
                # === HOOK: on_llm_start (non-tool path, Phase 9) ===
                _llm_ctx = None
                if hasattr(self, '_hooks') and self._hooks is not None and not self._hooks.is_empty():
                    from magic_agents.hooks.context_factory import HookContextFactory
                    _llm_ctx = HookContextFactory.build_llm_context(
                        execution_id=getattr(self._hooks, 'execution_id', ''),
                        run_id=getattr(self._hooks, 'run_id', ''),
                        node_id=self.node_id,
                        node_type=self.node_type or '',
                        node_class=self.__class__.__name__,
                        model=client.llm.model,
                        streaming=False,
                    )
                    await self._hooks.invoke("on_llm_start", _llm_ctx)

                intention = await core_generate(client.llm.async_generate, chat, **provider_options, **self.extra_data)
                self._record_response(intention)

                # === HOOK: on_llm_end (non-tool non-streaming path, Phase 0 R0.4) ===
                if _llm_ctx is not None:
                    usage = getattr(intention, 'usage', None)
                    usage_outputs = self._usage_detail_outputs(usage, response_id=getattr(intention, 'id', None))
                    finish_reason = None
                    if hasattr(intention, 'choices') and intention.choices:
                        finish_reason = intention.choices[0].finish_reason
                    _llm_ctx.outputs = {
                        "model": getattr(intention, 'model', ''),
                        "content": getattr(intention, 'content', ''),
                        "finish_reason": finish_reason,
                        **usage_outputs,
                    }
                    await self._hooks.invoke("on_llm_end", _llm_ctx)
                    # Single-call path — fire on_llm_loop_end with total_iterations: 1
                    _llm_ctx.outputs["total_iterations"] = 1
                    await self._hooks.invoke("on_llm_loop_end", _llm_ctx)

                self.generated = intention.content or ""
                final_tool_calls = getattr(intention, 'tool_calls', []) or []
                # Phase 0: emit LLM_GENERATION for execution tree persistence
                # TODO: verify on_llm_end carries cached/reasoning/audio token fields
                # before removing _emit_llm_generation fallback (P1-NEW)
                yield self._emit_llm_generation(intention)

            for frame in self._native_frames(intention, client.llm.model):
                yield frame
        else:
            logger.info("NodeLLM:%s streaming generation with model=%s", self.node_id, client.llm.model)

            if agent_loop_required:
                # Streaming tool-enabled path
                self._warn_unsupported_engine(client)

                user_msg, sys_msg, extra_messages = agent_loop_inputs(chat)

                # The tool manifest, when the node declares it (tool_manifest).
                if self._tool_manifest and native_options.get("continuation") is None and (tools_schemas or (subagent_bundle and subagent_bundle.registered_count > 0)):
                    manifest = self._build_tool_manifest(
                        tools_schemas=tools_schemas,
                        tool_functions=tool_functions,
                        subagent_bundle=subagent_bundle,
                        mcp_instructions=mcp_instructions,
                    )
                    if manifest:
                        sys_msg = manifest + "\n\n" + (sys_msg or "")

                hook_relay = self._loop_relay(client, client_tool_names, tool_functions)
                last_chunk = None
                stream = client.run_agent_stream_async(
                    user_input=user_msg,
                    system_prompt=sys_msg,
                    tools=tools_schemas,
                    tool_functions=tool_functions,
                    hooks=hook_relay,
                    task_executor=native_executor,
                    extra_messages=extra_messages or None,
                    **loop_options()
                )
                try:
                    async for chunk in stream:
                        # Every turn's text, as streamed (the content output is the answer: see below).
                        self.generated += chunk.choices[0].delta.content or ''
                        last_chunk = chunk
                        hook_relay.observe_stream_chunk(chunk)
                        # What the loop did before this chunk comes first: the
                        # previous turn's tool calls and results (the loop yields
                        # nothing while its tools run).
                        for event in self._drain_loop_events(hook_relay, tool_functions):
                            yield event
                        for frame in self._stream_frames(chunk):
                            yield frame
                    # Capture tool_calls from the last chunk
                    if last_chunk:
                        if hook_relay is not None and hook_relay.collected_tool_calls:
                            final_tool_calls = list(hook_relay.collected_tool_calls)
                        else:
                            final_tool_calls = getattr(last_chunk.choices[0].delta, 'tool_calls', []) or []
                        # P1-NEW: _emit_llm_generation removed for HookRelay path — data parity confirmed
                except ClientToolCallsPending as stop:
                    pending_stop = stop
                    hook_relay.complete_pending_turn(stop.results)
                except Exception:
                    # Account for started calls and child work even when a later
                    # provider call or the parent execution budget fails. Do not
                    # yield on GeneratorExit/CancelledError during stream closure.
                    for event in self._drain_loop_events(hook_relay, tool_functions):
                        yield event
                    raise
                finally:
                    try:
                        await stream.aclose()
                    finally:
                        await hook_relay.flush_pending_hooks()
                # What came after the last chunk: the executed calls (and
                # results) of the turn the run stopped at for the caller's tools.
                for event in self._drain_loop_events(hook_relay, tool_functions):
                    yield event
                self._reasoning_parts = list(hook_relay.reasoning_parts)
                # The content output is the answer, as not streamed: the final
                # turn's text (the last turn's at a stop for the caller's tools).
                # The text of the turns before it was only for the stream.
                answer = self._loop_answer(hook_relay)
                if answer is not None:
                    self.generated = answer
            elif tools_schemas:
                # Schema-only tools with streaming
                # === HOOK: on_llm_start (schema-only tools streaming path, Phase 0 R0.2) ===
                _llm_ctx = None
                if hasattr(self, '_hooks') and self._hooks is not None and not self._hooks.is_empty():
                    from magic_agents.hooks.context_factory import HookContextFactory
                    _llm_ctx = HookContextFactory.build_llm_context(
                        execution_id=getattr(self._hooks, 'execution_id', ''),
                        run_id=getattr(self._hooks, 'run_id', ''),
                        node_id=self.node_id,
                        node_type=self.node_type or '',
                        node_class=self.__class__.__name__,
                        model=client.llm.model,
                        streaming=True,
                        llm_config={
                            "model": client.llm.model,
                            "provider": getattr(client.llm, 'engine_name', ''),
                            "tools_schemas": tools_schemas,
                        },
                    )
                    await self._hooks.invoke("on_llm_start", _llm_ctx)

                self._warn_unsupported_engine(client)
                last_chunk = None
                stream_tool_calls: dict[int, dict] = {}
                async with aclosing(core_stream(client.llm.async_stream_generate, chat, tools=tools_schemas, **provider_options, **self.extra_data)) as native_source:
                    async for i in native_source:
                        self.generated += i.choices[0].delta.content or ''
                        last_chunk = i
                        self._accumulate_stream_tool_calls(stream_tool_calls, i)
                        for frame in self._stream_frames(i):
                            yield frame
                if last_chunk:
                    # === HOOK: on_llm_end (schema-only tools streaming path, Phase 0 R0.2) ===
                    if _llm_ctx is not None:
                        usage = getattr(last_chunk, 'usage', None)
                        usage_outputs = self._usage_detail_outputs(usage, response_id=getattr(last_chunk, 'id', None))
                        finish_reason = None
                        if hasattr(last_chunk, 'choices') and last_chunk.choices:
                            finish_reason = last_chunk.choices[0].finish_reason
                        _llm_ctx.outputs = {
                            "model": getattr(last_chunk, 'model', ''),
                            "content": self.generated,
                            "finish_reason": finish_reason,
                            **usage_outputs,
                        }
                        await self._hooks.invoke("on_llm_end", _llm_ctx)
                        # Single-call path — fire on_llm_loop_end with total_iterations: 1
                        _llm_ctx.outputs["total_iterations"] = 1
                        await self._hooks.invoke("on_llm_loop_end", _llm_ctx)

                    final_tool_calls = self._finalize_stream_tool_calls(stream_tool_calls)
                    # Phase 0: emit LLM_GENERATION for execution tree persistence
                    # TODO: verify on_llm_end carries cached/reasoning/audio token fields
                    # before removing _emit_llm_generation fallback (P1-NEW)
                    yield self._emit_llm_generation(last_chunk)
            else:
                # Existing streaming path: no tools
                # === HOOK: on_llm_start (non-tool streaming, Phase 9) ===
                _llm_ctx = None
                if hasattr(self, '_hooks') and self._hooks is not None and not self._hooks.is_empty():
                    from magic_agents.hooks.context_factory import HookContextFactory
                    _llm_ctx = HookContextFactory.build_llm_context(
                        execution_id=getattr(self._hooks, 'execution_id', ''),
                        run_id=getattr(self._hooks, 'run_id', ''),
                        node_id=self.node_id,
                        node_type=self.node_type or '',
                        node_class=self.__class__.__name__,
                        model=client.llm.model,
                        streaming=True,
                    )
                    await self._hooks.invoke("on_llm_start", _llm_ctx)

                last_chunk = None
                async with aclosing(core_stream(client.llm.async_stream_generate, chat, **provider_options, **self.extra_data)) as native_source:
                    async for i in native_source:
                        self.generated += i.choices[0].delta.content or ''
                        last_chunk = i
                        for frame in self._stream_frames(i):
                            yield frame
                if last_chunk:
                    final_tool_calls = getattr(last_chunk.choices[0].delta, 'tool_calls', []) or []
                    # Phase 0: emit LLM_GENERATION for execution tree persistence
                    # TODO: verify on_llm_end carries cached/reasoning/audio token fields
                    # before removing _emit_llm_generation fallback (P1-NEW)
                    yield self._emit_llm_generation(last_chunk)

                # === HOOK: on_llm_end (non-tool streaming path, Phase 0 R0.4) ===
                if _llm_ctx is not None:
                    usage = getattr(last_chunk, 'usage', None) if last_chunk else None
                    usage_outputs = self._usage_detail_outputs(
                        usage,
                        response_id=getattr(last_chunk, 'id', None) if last_chunk else None,
                    )
                    finish_reason = None
                    if last_chunk and hasattr(last_chunk, 'choices') and last_chunk.choices:
                        finish_reason = last_chunk.choices[0].finish_reason
                    _llm_ctx.outputs = {
                        "model": getattr(last_chunk, 'model', '') if last_chunk else '',
                        "content": self.generated,
                        "finish_reason": finish_reason,
                        **usage_outputs,
                    }
                    await self._hooks.invoke("on_llm_end", _llm_ctx)
                    # Single-call path — fire on_llm_loop_end with total_iterations: 1
                    _llm_ctx.outputs["total_iterations"] = 1
                    await self._hooks.invoke("on_llm_loop_end", _llm_ctx)
        # if self.json_output:
        #     print(self.generated)
        #     self.generated = json.loads(self.generated)

        if coordination is not None and self.node_id in coordination.roles:
            self.generated = coordination.final_candidate(self.node_id)
            if self.generated is None:
                raise RuntimeError("Coordinated loop did not retain a complete final candidate")
        if self.stream and not agent_loop_required:
            self._reasoning_parts = [self._streamed_reasoning] if self._streamed_reasoning else []

        # Calls the caller runs: the run ended at a turn that made them (no
        # final answer), with what to add to the history before their results.
        client_messages = None
        answer_pending = False
        if schema_only_tools_present:
            if pending_stop is not None:
                final_tool_calls = hook_relay.pending_tool_calls(pending_stop.pending)
                # A service-bound terminal action closes this invocation. Sending
                # its private retrieval history as a client continuation would
                # expose results and invite a second run for the same turn.
                client_messages = [] if remote is not None else hook_relay.client_messages()
            elif agent_loop_required:
                final_tool_calls = []  # Every call was executed; the loop answered.
            else:
                client_messages = ([_assistant_call_message(self.generated, final_tool_calls)]
                                   if final_tool_calls else [])
            answer_pending = bool(final_tool_calls)

        async for item in self._final_output_frames(final_tool_calls, tools_schemas, tool_functions,
                                                   schema_only_tools_present, client.llm.model,
                                                   client_messages=client_messages, answer_pending=answer_pending):
            yield item

    async def _final_output_frames(self, final_tool_calls, tools_schemas, tool_functions,
                                   schema_only_tools_present, model, *, client_messages=None, answer_pending=False):
        """Format the completed native response on its configured output handles."""
        structured_request = self.extra_data.get('structured_output') or self._structured_fallback
        structured = None
        if structured_request is not None and not answer_pending:
            from magic_llm import validate_structured_output
            answer = self.generated if isinstance(self.generated, str) else json.dumps(self.generated)
            if self._structured_fallback is not None:
                # Plain JSON mode: the JSON in the reply (a code block, else the outermost braces).
                answer = self._json_candidate(answer) or answer
            # Raises StructuredOutputValidationError (STRUCTURED_OUTPUT_INVALID):
            # nothing is delivered for a reply that breaks its schema.
            structured = validate_structured_output(answer, structured_request['schema'])
        yield self.yield_static('\n\n'.join(self._reasoning_parts), content_type=self.OUTPUT_HANDLE_REASONING)
        if structured_request is not None:
            # None when the run ended at a turn calling the caller's tools.
            yield self.yield_static(structured, content_type=self.OUTPUT_HANDLE_STRUCTURED)
        # The tool calls whenever the tools input is connected (an empty tools
        # list included), so a consumer of tool_calls never waits for nothing.
        # They come before the content, so a content failure never holds them back.
        if tools_schemas or tool_functions or self._tools_connected():
            if schema_only_tools_present:
                final_tool_calls = self._schema_only_tool_call_envelope(final_tool_calls, client_messages)
                if final_tool_calls["tool_calls"]:
                    yield self._emit_schema_only_tool_call_debug(final_tool_calls)
            yield self.yield_static(final_tool_calls, content_type=self.OUTPUT_HANDLE_TOOL_CALLS)
        if self.json_output:
            if answer_pending:
                # The run ended at calls the caller runs: the text is not the answer.
                self.generated = None
            else:
                self.generated = self._parse_json_output(self.generated)
        # Yield on the configured output handle
        yield self.yield_static(self.generated, content_type=self.OUTPUT_HANDLE_GENERATED)

    @staticmethod
    def _json_candidate(text: str) -> str:
        """The JSON text of a reply: the first fenced code block, else the outermost
        ``{...}``, else the whole text (stripped)."""
        matches = re.findall(r'```(?:json)?\s*(.*?)\s*```', text, re.DOTALL)
        if matches:
            return matches[0].strip()
        match = re.search(r'\{.*\}', text, re.DOTALL)
        return match.group().strip() if match else text.strip()

    def _parse_json_output(self, text) -> Any:
        """The JSON value of a json_output reply (see ``_json_candidate``). A reply with
        no JSON, or one that does not parse, fails the node (``LLM_JSON_OUTPUT_INVALID``)."""
        from magic_agents.hooks.invocation_control import OperationFailure
        text = text if isinstance(text, str) else ''
        candidate = self._json_candidate(text)
        if not candidate:
            raise OperationFailure(
                LLM_JSON_OUTPUT_INVALID,
                f"llm node '{self.node_id}': json_output is on and the reply has no JSON",
                details={'reason': 'no_json', 'reply_length': len(text)})
        try:
            return json.loads(candidate)
        except json.JSONDecodeError as error:
            raise OperationFailure(
                LLM_JSON_OUTPUT_INVALID,
                f"llm node '{self.node_id}': json_output is on and the reply is not valid JSON: {error.msg} "
                f"(line {error.lineno}, column {error.colno})",
                details={'reason': 'invalid_json', 'reply_length': len(text), 'position': error.pos}) from None

    def _record_response(self, response) -> None:
        """Keep the reasoning and provider records of one non-streamed response."""
        reasoning = getattr(response, 'reasoning_content', None)
        if isinstance(reasoning, str) and reasoning:
            self._reasoning_parts.append(reasoning)
        self._provider_extra = merge_provider_extra(self._provider_extra, getattr(response, 'provider_extra', None))

    def _native_frames(self, intention, model):
        """The stream frames of a non-streamed reply: its reasoning, then its content.

        The content frame's ``extras`` carry the provider records of the
        response(s) (``request_adjustments`` of every request); None when there
        are none.
        """
        response_id = getattr(intention, "id", None) or uuid.uuid4().hex
        response_model = getattr(intention, "model", None) or model
        for reasoning in self._reasoning_parts:
            yield self.yield_static(ChatCompletionModel(
                id=response_id, model=response_model,
                choices=[ChoiceModel(delta=DeltaModel(content=None, reasoning_content=reasoning))]),
                content_type=self.OUTPUT_HANDLE_REASONING_STREAM)
        # The provider's finish reason (stop, length, tool_calls, content_filter) and
        # its own spelling, as magic-llm reports them on the response.
        choices = getattr(intention, 'choices', None) or []
        choice = choices[0] if choices else None
        finish_reason = getattr(choice, 'finish_reason', None) if choice is not None else getattr(
            intention, 'finish_reason', None)
        yield self.yield_static(ChatCompletionModel(
            id=response_id,
            model=response_model,
            choices=[ChoiceModel(delta=DeltaModel(content=intention.content or ''), finish_reason=finish_reason,
                                 native_finish_reason=getattr(choice, 'native_finish_reason', None))],
            usage=intention.usage, extras=self._content_extras(self._provider_extra)),
            content_type=self.OUTPUT_HANDLE_CONTENT)

    def _content_extras(self, extras) -> Optional[dict]:
        """A content event's extras: the provider records, and (structured output on)
        ``structured_output``: ``{"path": "native"}``, or ``{"path": "json_output",
        "unsupported": {provider, feature}}`` when the reply was asked in plain JSON mode."""
        merged = dict(extras) if isinstance(extras, dict) else ({'value': extras} if extras is not None else {})
        if self._structured_record is not None:
            merged['structured_output'] = dict(self._structured_record)
        return merged or None

    def _stream_frames(self, chunk):
        """Route one streamed chunk: its reasoning to the reasoning stream, the rest to content.

        A chunk without reasoning goes to content unchanged. A chunk with
        reasoning is split; its content part is dropped when nothing is left
        in it (no text, tool calls, finish reason, usage counts or extras).
        """
        choices = getattr(chunk, 'choices', None) or []
        delta = getattr(choices[0], 'delta', None) if choices else None
        if choices and choices[0].finish_reason and self._structured_record is not None:
            # The chunk that ends a reply records the structured-output path.
            chunk = chunk.model_copy(update={'extras': self._content_extras(chunk.extras)})
        if not isinstance(delta, DeltaModel) or not (delta.reasoning_content or delta.reasoning
                                                     or delta.reasoning_details):
            yield self.yield_static(chunk, content_type=self.OUTPUT_HANDLE_CONTENT)
            return
        self._streamed_reasoning += delta.reasoning_content or ''
        yield self.yield_static(ChatCompletionModel(
            id=chunk.id, model=chunk.model, created=chunk.created,
            choices=[ChoiceModel(index=choices[0].index, delta=DeltaModel(
                content=None, reasoning_content=delta.reasoning_content, reasoning=delta.reasoning,
                reasoning_details=delta.reasoning_details))]),
            content_type=self.OUTPUT_HANDLE_REASONING_STREAM)
        rest = delta.model_copy(update={'reasoning_content': None, 'reasoning': None, 'reasoning_details': None})
        usage = getattr(chunk, 'usage', None)
        counted = usage is not None and any(getattr(usage, name, 0) for name in
                                            ('prompt_tokens', 'completion_tokens', 'total_tokens'))
        if (rest.content or rest.tool_calls or rest.refusal or rest.annotations or choices[0].finish_reason
                or counted or chunk.extras):
            yield self.yield_static(chunk.model_copy(update={'choices': [
                choices[0].model_copy(update={'delta': rest}), *choices[1:]]}),
                content_type=self.OUTPUT_HANDLE_CONTENT)

    def _emit_llm_generation(self, intention, duration_ms: Optional[float] = None) -> dict:
        """Emit a structured LLM_GENERATION debug event for execution tree persistence.
        
        Phase 0 cross-repo instrumentation: called after every LLM provider response
        (both stream and non-stream). The event includes model, token counts,
        duration, and provider_request_id.
        
        Args:
            intention: The ChatCompletionModel or synthetic response.
            duration_ms: Optional measured call duration.
            
        Returns:
            Debug event dict suitable for yielding via SYSTEM_EVENT_DEBUG channel.
        """
        usage = getattr(intention, 'usage', None)
        usage_outputs = self._usage_detail_outputs(
            usage,
            response_id=getattr(intention, 'id', None),
        )
        event_payload = {
            'event_type': 'LLM_GENERATION',
            'node_id': self.node_id,
            'model': getattr(intention, 'model', 'unknown'),
            **usage_outputs,
        }
        if duration_ms is not None:
            event_payload['duration_ms'] = duration_ms
        return {
            'type': 'debug',
            'content': event_payload,
        }

    def _capture_internal_state(self):
        """Capture LLM-specific internal state for debugging."""
        state = super()._capture_internal_state()
        
        # Add LLM-specific variables
        state['stream'] = self.stream
        state['json_output'] = self.json_output
        state['iterate'] = self.iterate
        generated = "" if self.generated is None else self.generated
        if isinstance(generated, str):
            state['generated'] = generated[:500] if len(generated) > 500 else generated
        else:
            state['generated'] = self._safe_value(generated)
        state['extra_data'] = self.extra_data
        
        # STM windowing diagnostics (no-CHAT path) (M3)
        state['max_messages'] = self._max_messages
        state['max_input_tokens'] = self._max_input_tokens
        state['truncation_strategy'] = self._truncation_strategy
        state['history_messages_count'] = len(self._history_messages)
        if self._skills_bundle is not None:
            state['skills'] = {**self._skills_bundle.safe_summary(),
                'loaded_ids': list(self._skills_relay.skills_loaded_ids) if self._skills_relay is not None else []}
        
        return state
    
    async def __call__(self, chat_log, **kwargs):
        # if configured to iterate inside a Loop, always re-run instead of using cached response
        if getattr(self, 'iterate', False):
            self._response = None
        async with aclosing(super().__call__(chat_log, **kwargs)) as source:
            async for result in source:
                yield result


def _openai_tool_call(call: Any) -> dict:
    """``{id, type, function: {name, arguments}}`` of a provider tool call (dict or model).

    The call's ``extra_content`` (provider data it goes back with: Google's
    ``{"google": {"thought_signature": ...}}``) stays on it, as received.
    """
    if hasattr(call, 'model_dump'):
        call = call.model_dump(exclude_none=True)
    call = call if isinstance(call, dict) else {}
    function = call.get('function') if isinstance(call.get('function'), dict) else {}
    arguments = function.get('arguments')
    result = {'id': call.get('id'), 'type': 'function',
              'function': {'name': function.get('name'),
                           'arguments': arguments if isinstance(arguments, str) else json.dumps(arguments or {})}}
    if isinstance(call.get('extra_content'), dict):
        result['extra_content'] = copy.deepcopy(call['extra_content'])
    return result


def _assistant_call_message(text: Any, calls: list) -> dict:
    """The assistant message of a turn that called tools, in OpenAI format."""
    return {'role': 'assistant', 'content': text if isinstance(text, str) and text else None,
            'tool_calls': [_openai_tool_call(call) for call in calls]}


class ClientToolCallsPending(Exception):
    """The model called tools the caller runs: the agent loop stops after this turn.

    ``pending`` are those calls (magic-llm ``CanonicalToolCall``); ``results``
    the results of the calls of the same turn the runtime executed.
    """

    def __init__(self, pending: list, results: list):
        super().__init__(f"The model called {len(pending)} tool(s) the caller runs")
        self.pending = pending
        self.results = results


class _ClientCallStop:
    """Mixin over magic-llm's ToolExecutor: runs a turn's executed calls, then stops the loop.

    A call to a schema-only tool is never executed here; it ends the run with
    ``ClientToolCallsPending``. A schema-only call whose arguments are not
    valid JSON gets the executor's own error result, so the model can retry.
    """

    _client_tool_names: frozenset = frozenset()

    async def execute_parallel_async(self, tool_calls):
        pending = [call for call in tool_calls if call.name in self._client_tool_names
                   and getattr(call, 'arguments_error', None) is None]
        if not pending:
            return await super().execute_parallel_async(tool_calls)
        executed = [call for call in tool_calls if all(call is not item for item in pending)]
        results = await super().execute_parallel_async(executed) if executed else []
        raise ClientToolCallsPending(pending, results)


_CLIENT_STOP_CLASSES: dict = {}


def _stop_on_client_calls(executor: Any, client: Any, names: frozenset, deduplicate: bool) -> Any:
    """A tool executor for the agent loop that stops at calls to the tools in ``names``.

    Keeps the executor the loop would use (the given one, else the client's
    task executor, else a default ToolExecutor) and its class: forks it and
    mixes in ``_ClientCallStop``.
    """
    from magic_llm.agent.tool_executor import ToolExecutor
    if executor is None:
        task_executor = getattr(client, '_task_executor', None)
        executor = (task_executor.fork() if task_executor is not None
                    else ToolExecutor(per_tool_timeout=30.0, enable_dedup=deduplicate))
    else:
        executor = executor.fork()
    base = type(executor)
    if not issubclass(base, _ClientCallStop):
        stop_class = _CLIENT_STOP_CLASSES.get(base)
        if stop_class is None:
            stop_class = _CLIENT_STOP_CLASSES[base] = type(f'ClientCallStop{base.__name__}', (_ClientCallStop, base), {})
        executor.__class__ = stop_class
    executor._client_tool_names = frozenset(names)
    return executor


class _ApprovalGate:
    """Mixin over magic-llm's ToolExecutor: calls of tools that declare approval wait for one.

    A turn with a call that has no answer in the run's record runs nothing: it
    records one ``approval`` request per such call and raises
    ``InterruptPending``. A continuation replays the turn's confirmed response;
    each approved call runs, each rejected call returns the person's message
    (or the declared ``rejection``) as an error result, ``ToolCallRejected``.
    """

    _approvals: dict = {}
    _approval_node_id: str = ''

    async def execute_parallel_async(self, tool_calls):
        from magic_llm.agent.types import ToolResult
        from magic_agents.execution.interrupts import (InterruptError, InterruptPending, answer_schema, make_request,
                                                       record_request, stored_answer)
        from magic_agents.execution.recorder import current_node, current_scope
        scope, invocation = current_scope(), current_node()
        if scope is None or invocation is None:
            raise InterruptError('interrupt_requires_execution_store',
                                 f"NodeLLM:{self._approval_node_id} calls a tool that needs approval; the run "
                                 f"must be recorded")
        waiting, rejected = [], {}
        for call in tool_calls:
            approval = self._approvals.get(call.name)
            if approval is None or getattr(call, 'arguments_error', None) is not None:
                continue
            request = make_request(scope, self._approval_node_id, invocation.execution_id, kind='approval',
                                   message=approval.get('message'), schema=answer_schema('approval'),
                                   payload={'tool': call.name, 'tool_call_id': call.id,
                                            'arguments': call.arguments}, key=call.id)
            found, answer = stored_answer(scope, request['interrupt_id'])
            if not found:
                waiting.append(request)
            elif not answer['approved']:
                rejected[call.id] = answer.get('message') or approval['rejection']
        if waiting:
            for request in waiting:
                await record_request(scope, self._approval_node_id, request)
            raise InterruptPending(waiting)
        allowed = [call for call in tool_calls if call.id not in rejected]
        results = iter(await super().execute_parallel_async(allowed) if allowed else [])
        return [ToolResult(tool_call_id=call.id, name=call.name, content=rejected[call.id], is_error=True,
                           error=rejected[call.id], error_type='ToolCallRejected')
                if call.id in rejected else next(results) for call in tool_calls]


_APPROVAL_GATE_CLASSES: dict = {}


def _gate_approvals(executor: Any, client: Any, approvals: dict, node_id: str, deduplicate: bool) -> Any:
    """A tool executor for the agent loop whose calls to ``approvals`` tools wait for one."""
    from magic_llm.agent.tool_executor import ToolExecutor
    if executor is None:
        task_executor = getattr(client, '_task_executor', None)
        executor = (task_executor.fork() if task_executor is not None
                    else ToolExecutor(per_tool_timeout=30.0, enable_dedup=deduplicate))
    else:
        executor = executor.fork()
    base = type(executor)
    if not issubclass(base, _ApprovalGate):
        gate_class = _APPROVAL_GATE_CLASSES.get(base)
        if gate_class is None:
            gate_class = _APPROVAL_GATE_CLASSES[base] = type(f'ApprovalGate{base.__name__}', (_ApprovalGate, base), {})
        executor.__class__ = gate_class
    executor._approvals = dict(approvals)
    executor._approval_node_id = node_id
    return executor


def _llm_setting(handle: str, port: str, setting: str, description: str, rename=None, **kwargs) -> Port:
    kwargs.setdefault('cardinality', 'one')  # a setting takes one value
    return Port(handle, port, description, rename=rename or (setting,), setting=setting, name=setting, **kwargs)


_LLM_RENAME_CONTENT = ('output_content', 'streaming')
_LLM_RENAME_GENERATED = ('output_generated', 'generated')
_LLM_RENAME_TOOL_CALLS = ('output_tool_calls',)


def _llm_outputs(content_type: str, content_description: str) -> tuple:
    """The llm's outputs; ``content`` has ``content_type`` (TEXT, or JSON with json_output)."""
    return (
        Port(NodeLLM.DEFAULT_OUTPUT_CONTENT, T.TEXT, "The reply as it streams (an agent loop: every turn's text, in order).",
             stream=True,
             rename=_LLM_RENAME_CONTENT, name='stream'),
        Port(NodeLLM.DEFAULT_OUTPUT_GENERATED, content_type, content_description, rename=_LLM_RENAME_GENERATED,
             name='content'),
        Port(NodeLLM.DEFAULT_OUTPUT_TOOL_CALLS, T.JSON,
             'Tool calls, when tools are connected. With schema-only tools: the calls the caller runs '
             '(tool_calls) and the messages to add before their results (messages).',
             rename=_LLM_RENAME_TOOL_CALLS, name='tool_calls'),
        Port(NodeLLM.DEFAULT_OUTPUT_STRUCTURED, T.JSON,
             'The reply parsed and validated against the schema (structured_output or the schema input); '
             'null when the run ended at calls the caller runs.',
             rename=('output_structured',), name='structured'),
        Port(NodeLLM.DEFAULT_OUTPUT_REASONING, T.TEXT,
             "The model's reasoning text: every response's, joined by a blank line; empty when there is none.",
             rename=('output_reasoning',), name='reasoning'),
        Port(NodeLLM.DEFAULT_OUTPUT_REASONING_STREAM, T.TEXT,
             "The model's reasoning as it streams (the run's 'reasoning' events); never part of 'stream'.",
             stream=True, rename=('output_reasoning_stream',), name='reasoning_stream'),
    )


register_node(NodeDefinition(
    type='llm',
    title='Model call',
    category='model',
    description=('Calls the model. With executable tools connected it runs the agent loop; a call to a '
                 'schema-only tool ends the run with the pending calls on the tool-calls output.'),
    node_class=NodeLLM,
    config_model=LlmNodeModel,
    factory=lambda data, extra, context: NodeLLM(data=LlmNodeModel(**data), **extra,
                                                  tool_service=context.node_deps().get('tool_service')),
    inputs=(
        Port(NodeLLM.DEFAULT_INPUT_CLIENT_PROVIDER, T.MODEL, 'The model client.', required=True,
             cardinality='one', rename=('client_provider', 'client'), name='client'),
        Port(NodeLLM.DEFAULT_INPUT_CHAT, T.MESSAGES,
             "The conversation: a chat node's output, or a list of role/content messages (the chat input's "
             "history, a MESSAGES input). A list is windowed by this node's max_messages and bounded by its "
             "max_input_tokens; nothing is left out when they are unset. The message input is added as the "
             "last user turn.", cardinality='one', rename=('chat',), name='chat'),
        Port(NodeLLM.DEFAULT_INPUT_SYSTEM_CONTEXT, T.TEXT, 'System prompt.', cardinality='one',
             rename=('system_context', 'system'), name='system'),
        Port(NodeLLM.DEFAULT_INPUT_USER_MESSAGE, T.TEXT, 'User message.', cardinality='one',
             rename=('user_message', 'message'), name='message'),
        Port('handle-tool-definition', T.TOOL,
             'Tools: each edge connects one tool provider (a node_tool, fetch, python_exec, inner or mcp '
             'tool, or a TOOL graph input with a list of tool definitions).',
             cardinality='many', merge_policy='collect', name='tools'),
        Port(NodeLLM.DEFAULT_INPUT_SKILLS, T.SKILL, 'Skill catalogs.', cardinality='many', merge_policy='collect',
             rename=('skills',), name='skills'),
        _llm_setting(NodeLLM.DEFAULT_INPUT_TEMPERATURE, T.JSON, 'temperature', 'Temperature for this run.'),
        _llm_setting(NodeLLM.DEFAULT_INPUT_TOP_P, T.JSON, 'top_p', 'top_p for this run.'),
        _llm_setting(NodeLLM.DEFAULT_INPUT_MAX_TOKENS, T.JSON, 'max_tokens', 'Output token budget for this run.'),
        _llm_setting(NodeLLM.DEFAULT_INPUT_REASONING_EFFORT, T.TEXT, 'reasoning_effort',
                     'Reasoning effort for this run.'),
        _llm_setting(NodeLLM.DEFAULT_INPUT_STREAM, T.JSON, 'stream', 'Whether to stream this run.'),
        _llm_setting(NodeLLM.DEFAULT_INPUT_ITERATE, T.JSON, 'iterate', 'Whether to re-run on each loop iteration.'),
        _llm_setting(NodeLLM.DEFAULT_INPUT_JSON_OUTPUT, T.JSON, 'json_output', 'Whether to parse the reply as JSON.',
                     rename=('json_output', 'json_mode')),
        Port(NodeLLM.DEFAULT_INPUT_SCHEMA, T.SCHEMA,
             'JSON Schema of the reply for this run: turns structured output on and replaces '
             'structured_output.schema.', cardinality='one', rename=('schema',), setting='structured_output',
             name='schema'),
    ),
    input_families=(
        # How build() implements the ``tools`` input: one numbered slot per edge.
        PortFamily('tools', T.TOOL, 'Tool slots: build() names them handle-tool-definition-<n>.',
                   prefix=NodeLLM.DEFAULT_INPUT_TOOL_PREFIX, rename_prefix='tool_prefix',
                   generated_prefix=NodeLLM.DEFAULT_INPUT_TOOL_PREFIX + 'definition-',
                   shares='handle-tool-definition', internal=True),
    ),
    outputs=_llm_outputs(T.TEXT, "The complete reply (an agent loop: its final turn's text)."),
    modes=(
        NodeMode('json_output',
                 any_of(field_equals('json_output', True),
                        all_of(field_equals('json_output', False, default=False), field_equals('json_mode', True))),
                 'json_output (or json_mode): the complete reply is parsed as JSON.',
                 outputs=_llm_outputs(T.JSON, "The reply, parsed as JSON (an agent loop: its final turn's).")),
    ),
    field_aliases={'json_mode': 'json_output', 'max_output_tokens': 'max_tokens'},
    extra_data=True,
))
