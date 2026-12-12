import asyncio
import hashlib
import json
import logging
from datetime import UTC
import uuid
from typing import Any, Optional, AsyncGenerator

from magic_llm.model import ModelChat

from magic_agents.models.factory.Nodes.MemoryNodeModel import (
    MemoryEntry,
    ExtractedMemory,
    ExtractionResult,
    MemoryNodeModel,
)
from magic_agents.node_system.Node import Node
from magic_agents.registry import NodeDefinition, Port, PortType as T, register_node

logger = logging.getLogger(__name__)

# The event loop keeps only weak references to tasks; without a strong one a
# fire-and-forget extraction can be garbage-collected before it finishes.
_BACKGROUND_TASKS: set = set()


def _spawn_background(coro, *, name: str) -> asyncio.Task:
    task = asyncio.create_task(coro, name=name)
    _BACKGROUND_TASKS.add(task)
    task.add_done_callback(_BACKGROUND_TASKS.discard)
    return task


class NodeMemory(Node):
    coordination_external_dispatch_version = 1

    """Memory vector insights node — multi-phase async process.

    Receives a user message, optionally extracts structured memories via LLM,
    embeds and upserts them to a vector DB, searches for relevant past memories,
    and injects matching memories as <memory_content> prompt context.

    Follows a fail-open policy: any phase error logs a warning and continues
    to the next phase or yields the original message unchanged.

    <memory_content> is prompt annotation text — the runtime does NOT parse
    or validate XML. Content containing tag-like sequences passes through
    unmodified. This is NOT a security boundary.
    """

    DEFAULT_INPUT_HANDLE = 'handle_memory_input'
    DEFAULT_OUTPUT_HANDLE = 'handle_memory_output'
    DEFAULT_CLIENT_HANDLE = 'handle-client-provider'

    MEMORY_DELIMITER_OPEN = '<memory_content>'
    MEMORY_DELIMITER_CLOSE = '</memory_content>'

    def __init__(
        self,
        data: MemoryNodeModel,
        node_id: str,
        debug: bool = False,
        handles: Optional[dict] = None,
        **kwargs,
    ) -> None:
        super().__init__(debug=debug, node_id=node_id, **kwargs)

        # Extract constructor-injected dependencies
        self._vector_db = kwargs.pop('vector_db', None)
        self._embedding_client = kwargs.pop('embedding_client', None)
        self._client = kwargs.pop('client', None)
        self._client_wrapper = kwargs.pop('client_wrapper', None)
        # A graph-local node ID may repeat inside sibling INNER graphs.
        # Keep graph routing IDs unchanged while isolating persistent memory.
        self._scope_node_id = kwargs.pop('scope_node_id', node_id)
        if self._vector_db is None:
            from magic_agents.vector_storage import InMemoryVectorDB

            self._vector_db = InMemoryVectorDB()
            logger.info(
                "NodeMemory '%s': No vector_db provided. "
                "Auto-created ephemeral InMemoryVectorDB. "
                "Memory data is LOST on process restart.",
                self.node_id,
            )

        # Model data
        self._instructions = data.instructions
        self._seed_entries = data.memory_entries
        self._top_k = data.top_k
        self._context_messages_count = data.context_messages_count
        self._memory_entries: list[MemoryEntry] = []

        # NEW: history_messages injected from api.magic_llm deps
        self._history_messages: list[dict] = kwargs.pop('history_messages', [])
        # Optional API-side tracker lets request finalization await background
        # MEMORY extraction/upsert before computing client-visible usage totals.
        self._background_task_tracker = kwargs.pop('background_task_tracker', None)

        # Handle overrides
        handles = handles or {}
        self.INPUT_HANDLE = handles.get('input', self.DEFAULT_INPUT_HANDLE)
        self.OUTPUT_HANDLE = handles.get('output', self.DEFAULT_OUTPUT_HANDLE)
        self.CLIENT_HANDLE = handles.get('client', self.DEFAULT_CLIENT_HANDLE)
        # Edge validation discovers instance inputs from INPUT_* attributes;
        # without this alias a valid client edge is reported as unknown.
        self.INPUT_HANDLE_CLIENT = self.CLIENT_HANDLE

        # Per-process counters for _capture_internal_state
        self._extracted_count: int = 0
        self._injected_count: int = 0

    async def process(self, chat_log) -> AsyncGenerator[dict, None]:
        """Execute the 6-phase memory process with fail-open error handling.

        Phase 1 — Input: Get user message and MagicLLM client from input handles.
        Phase 2 — LLM Extraction (optional): Extract structured memories using LLM.
        Phase 3 — Embedding + Upsert: Embed new memories, upsert to vector DB.
        Phase 4 — Vector Search: Search for similar past memories.
        Phase 5 — Injection: Wrap matches in <memory_content>, prepend to message.
        Phase 6 — Yield: Emit the result on OUTPUT_HANDLE.
        """
        # Reset per-process counters
        self._extracted_count = 0
        self._injected_count = 0

        # =====================================================================
        # PHASE 1: Input
        # =====================================================================
        msg = self.get_input(self.INPUT_HANDLE)
        if not msg:
            # None or empty input -> yield empty passthrough
            yield self.yield_static("", content_type=self.OUTPUT_HANDLE)
            return

        msg_str = str(msg)

        client = self._client
        try:
            input_client = self.get_input(self.CLIENT_HANDLE)
            if input_client is not None:
                client = input_client
        except Exception as exc:
            logger.warning(
                "NodeMemory '%s': Failed to get client input: %s",
                self.node_id, exc,
            )

        if client is not None and callable(self._client_wrapper):
            client = self._client_wrapper(client)

        # =====================================================================
        # FIRE-AND-FORGET: Background extraction + upsert (Phases 2-3)
        # =====================================================================
        coordination = getattr(chat_log, 'coordination', None)
        if coordination is None and self._instructions and (client or self._embedding_client):
            background_coro = self._extract_and_upsert_background(msg_str, client, chat_log)
            if callable(self._background_task_tracker):
                try:
                    self._background_task_tracker(background_coro)
                except Exception as exc:
                    logger.warning(
                        "NodeMemory '%s': background_task_tracker failed, falling back to create_task: %s",
                        self.node_id,
                        exc,
                    )
                    _spawn_background(background_coro, name=f"mem-extract-{self.node_id}")
            else:
                _spawn_background(background_coro, name=f"mem-extract-{self.node_id}")

        # =====================================================================
        # SEQUENTIAL: Vector search + injection (Phases 4-6)
        # =====================================================================
        # PHASE 4: Vector Search
        # =====================================================================
        matches: list[MemoryEntry] = []
        if client or self._embedding_client:
            try:
                if self._embedding_client is None:
                    logger.warning(
                        "NodeMemory '%s': No embedding_client provided. Skipping embedding Phase 4.",
                        self.node_id,
                    )
                else:
                    query_embedding_resp = await self._embedding(msg_str, chat_log, 'query')

                    if query_embedding_resp is not None and query_embedding_resp.data:
                        matches = await self._vector_operation(chat_log, 'search',
                            query_embedding=query_embedding_resp.data[0].embedding,
                            top_k=self._top_k,
                            filter_scope={
                                "session_id": str(chat_log.id_chat) if chat_log.id_chat is not None else "",
                                "node_id": self._scope_node_id or "",
                            },
                        )
                    else:
                        logger.warning(
                            "NodeMemory '%s': async_embedding returned None "
                            "for query — skipping vector search. "
                            "Only OpenAI engines support embedding. "
                            "Memory enrichment disabled.",
                            self.node_id,
                        )

            except Exception as exc:
                if coordination is not None:
                    from magic_agents.coordination.dispatch import is_protected
                    if is_protected(exc): raise
                logger.warning(
                    "NodeMemory '%s': Vector search failed: %s",
                    self.node_id, exc,
                )

        # =====================================================================
        # PHASE 5: Injection
        # =====================================================================
        if matches:
            # Stores may return naive timestamps (e.g. legacy entries); treat
            # them as UTC so they still order against aware ones.
            sorted_matches = sorted(
                matches,
                key=lambda m: m.created_at if m.created_at.tzinfo else m.created_at.replace(tzinfo=UTC),
            )
            memory_blocks = "\n".join(
                f"<memory_content>{m.content}</memory_content>"
                for m in sorted_matches
            )
            self._injected_count = len(sorted_matches)
            result = f"{memory_blocks}\n{msg_str}"
        else:
            result = msg_str

        # =====================================================================
        # PHASE 6: Yield
        # =====================================================================
        if coordination is not None and self._instructions and (client or self._embedding_client):
            # Preserve future-turn memory semantics while retaining ownership:
            # finish this invocation's extraction/upsert before yielding output.
            await self._extract_and_upsert_background(msg_str, client, chat_log)
        yield self.yield_static(result, content_type=self.OUTPUT_HANDLE)

    async def _embedding(self, text, chat_log, purpose):
        scope = getattr(chat_log, 'coordination', None)
        engine = self._embedding_client.llm
        if scope is None: return await engine.async_embedding(text)
        if getattr(engine, 'external_embedding_control_version', None) != 1:
            from magic_agents.coordination.service import CoordinationError
            raise CoordinationError('adapter_unsupported', 'Embedding adapter lacks physical dispatch admission')
        session = scope.dispatch_session(self.node_id)
        return await engine.async_embedding(text, external_dispatch=session,
                                            external_kind='memory.embedding.' + purpose)

    async def _vector_operation(self, chat_log, operation_name, **arguments):
        scope = getattr(chat_log, 'coordination', None)
        function = getattr(self._vector_db, operation_name)
        if scope is None: return await function(**arguments)
        from magic_agents.vector_storage.in_memory_vector_db import InMemoryVectorDB
        guard = scope.capture_guard(self.node_id)
        guard()
        if type(self._vector_db) is InMemoryVectorDB:
            result = await function(**arguments)
            guard()
            return result
        session = scope.dispatch_session(self.node_id)
        request = {'backend': self._detect_vector_db_backend(), 'arguments': arguments}
        async def operation(): return await function(**arguments)
        return await session.call('memory.vector.' + operation_name, request, operation)

    async def _extract_and_upsert_background(
        self,
        msg_str: str,
        client: Any,
        chat_log: Any,
    ) -> None:
        """Fire-and-forget: extract memories from context + current msg, then embed+upsert.

        Runs asyncio.create_task from process() — errors are logged, never propagated.
        Memories become available to future process() calls (not current turn).

        Args:
            msg_str: Current user message string.
            client: MagicLLM client for LLM extraction.
            chat_log: ModelAgentRunLog for session context.

        Returns:
            None (fire-and-forget).
        """
        memory_entries: list[MemoryEntry] = []

        # ── Phase 2: LLM Extraction ──
        if self._instructions and client:
            try:
                json_instr = (
                    "\n\nYou MUST respond with a JSON object matching this schema: "
                    '{"memories": [{"content": "memory text", "trigger": "category"}]}'
                )
                extraction_chat = ModelChat(system=self._instructions + json_instr)

                # Include context messages if configured
                if self._context_messages_count > 0 and self._history_messages:
                    context_msgs = self._history_messages[-self._context_messages_count:]
                    skipped: dict[str, int] = {}
                    for hist_msg in context_msgs:
                        role = hist_msg.get('role', 'user')
                        content = hist_msg.get('content', '')
                        if role == 'user':
                            extraction_chat.add_user_message(content)
                        elif role == 'assistant':
                            extraction_chat.add_assistant_message(content)
                        elif role in ('system', 'developer'):
                            extraction_chat.add_system_message(content)
                        else:
                            skipped[role] = skipped.get(role, 0) + 1
                    if skipped:
                        # A tool result is only valid after the assistant turn that
                        # called it, and the extraction prompt keeps assistant text
                        # only, so such messages cannot be sent here.
                        logger.warning(
                            "Memory node %s: extraction context left out %s message(s) by role: %s",
                            self.node_id, sum(skipped.values()), skipped,
                        )

                extraction_chat.add_user_message(msg_str)

                scope = getattr(chat_log, 'coordination', None)
                options = {'provider_attempt_control': scope.attempt_control(self.node_id)} if scope is not None else {}
                result = await client.llm.async_generate(extraction_chat, json_output=True, **options)
                parsed = ExtractionResult(**json.loads(result.content))
                for mem in parsed.memories:
                    entry = MemoryEntry(
                        content=mem.content,
                        trigger=mem.trigger,
                    )
                    memory_entries.append(entry)
                self._extracted_count = len(memory_entries)
                self._memory_entries.extend(memory_entries)

            except Exception as exc:
                if getattr(chat_log, 'coordination', None) is not None:
                    from magic_agents.coordination.dispatch import is_protected
                    if is_protected(exc): raise
                logger.warning(
                    "NodeMemory '%s': Background extraction failed: %s",
                    self.node_id, exc,
                )
                return  # Nothing to embed/upsert

        # ── Phase 3: Embedding + Upsert ──
        if not memory_entries:
            return  # Nothing to upsert

        if self._embedding_client is None:
            logger.warning(
                "NodeMemory '%s': No embedding_client for background upsert.",
                self.node_id,
            )
            return

        try:
            for entry in memory_entries:
                try:
                    embedding_resp = await self._embedding(entry.content, chat_log, 'write')
                    if embedding_resp is not None and embedding_resp.data:
                        doc_id = str(uuid.uuid4())  # UUID4 ID

                        await self._vector_operation(chat_log, 'upsert',
                            id=doc_id,
                            embedding=embedding_resp.data[0].embedding,
                            metadata={
                                "doc_id": doc_id,
                                "memory_entry_id": entry.id,
                                "content": entry.content,
                                "trigger": entry.trigger,
                                "created_at": entry.created_at.isoformat(),
                                "session_id": str(chat_log.id_chat) if chat_log.id_chat is not None else "",
                                "node_id": self._scope_node_id or "",
                            },
                        )
                except Exception as exc:
                    if getattr(chat_log, 'coordination', None) is not None:
                        from magic_agents.coordination.dispatch import is_protected
                        if is_protected(exc): raise
                    logger.warning(
                        "NodeMemory '%s': Background upsert failed for entry: %s",
                        self.node_id, exc,
                    )
        except Exception as exc:
            if getattr(chat_log, 'coordination', None) is not None:
                from magic_agents.coordination.dispatch import is_protected
                if is_protected(exc): raise
            logger.warning(
                "NodeMemory '%s': Background upsert batch failed: %s",
                self.node_id, exc,
            )

    def _detect_vector_db_backend(self) -> str:
        """Detect vector DB backend type for diagnostic purposes.

        Returns:
            "ephemeral" — InMemoryVectorDB (auto-created or manually passed)
            "qdrant" — QdrantVectorDB
            "external" — any other VectorDB-compatible implementation
        """
        class_name = type(self._vector_db).__qualname__
        if class_name == "InMemoryVectorDB":
            return "ephemeral"
        if class_name == "QdrantVectorDB":
            return "qdrant"
        return "external"

    def _capture_internal_state(self) -> dict[str, Any]:
        """Capture NodeMemory-specific internal state for debugging."""
        state = super()._capture_internal_state()
        state["memory_entry_count"] = len(self._memory_entries)
        state["extracted_count"] = self._extracted_count
        state["injected_count"] = self._injected_count
        state["vector_db_available"] = self._vector_db is not None
        state["vector_db_backend"] = self._detect_vector_db_backend()
        state["top_k"] = self._top_k
        state["_context_messages_count"] = self._context_messages_count
        state["_history_messages_count"] = len(self._history_messages)
        return state


def _create_memory(data, extra, context):
    # Constructor dependencies (vector_db, embedding_client, ...) come from build(..., deps=...).
    return NodeMemory(**extra, data=MemoryNodeModel(**data), **context.node_deps())


register_node(NodeDefinition(
    type='memory',
    title='Memory',
    category='context',
    description='Long-term memory: stores memories from the conversation and prepends the relevant ones.',
    node_class=NodeMemory,
    config_model=MemoryNodeModel,
    factory=_create_memory,
    inputs=(
        Port(NodeMemory.DEFAULT_INPUT_HANDLE, T.TEXT, 'The message.', cardinality='one', rename=('input',),
             name='input'),
        Port(NodeMemory.DEFAULT_CLIENT_HANDLE, T.MODEL, 'Client for memory extraction.', rename=('client',),
             cardinality='one', name='client'),
    ),
    outputs=(
        Port(NodeMemory.DEFAULT_OUTPUT_HANDLE, T.TEXT, 'The message with relevant memories prepended.',
             rename=('output',), name='output'),
    ),
))
