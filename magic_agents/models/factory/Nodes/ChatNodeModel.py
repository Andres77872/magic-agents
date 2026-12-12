from typing import Literal, Optional, Any

from pydantic import ConfigDict, Field

from magic_agents.models.factory.Nodes.BaseNodeModel import BaseNodeModel


class ChatNodeModel(BaseNodeModel):
    """
    Chat node model - replaces None model in node_map.
    Backend-authoritative validation for session configuration.
    
    The JSON definition is the source of truth.
    Session management aligns with backend thread persistence contract.
    
    BACKEND-AUTHORITATIVE ARCHITECTURE:
    - Backend injects persisted + runtime history via `history_messages` field
    - NodeChat does NOT load persisted history from DB - backend prepares it
    - NodeChat composes additional layers on top of backend-provided base
    """
    
    # Session configuration
    session_id: Optional[str] = None  # Thread/conversation ID for persistence
    session_required: bool = False  # If True, enforce session presence (auto-create fallback)
    
    # History configuration - BACKEND-AUTHORITATIVE
    # history_messages: Backend-injected persisted + runtime messages (Slot 1)
    # This field is populated by backend via build() call, NOT from JSON config.
    # build() gives the run's history to chat nodes only: an llm has it when a
    # chat is wired to its chat input.
    history_messages: Optional[list[dict[str, Any]]] = None  # Backend-authoritative history base
    custom_messages: Optional[list[dict[str, Any]]] = None  # Pre-user context injection (Slot 3)
    messages_append_mode: bool = False  # False=legacy REPLACE, True=APPEND
    
    # Existing fields (legacy compatibility)
    message: Optional[str] = None  # Kept for backward compat; not primary input
    memory: Optional[dict[str, Any]] = None  # {stm, ltm, max_input_tokens} — DEPRECATED for max_input_tokens
    handles: Optional[dict[str, str]] = None  # Handle name overrides

    # STM windowing fields
    max_messages: Optional[int] = Field(
        default=None, ge=1,
        description="Most messages other than system messages a request carries, the current user "
                    "message included. Carried by the chat and applied once by magic-llm's ModelChat "
                    "when the request is sent: whole older turns are left out, oldest first (a turn is a "
                    "user message and what follows it, so a tool call stays with its results); system "
                    "messages and the current turn are always sent, and when the current turn alone has "
                    "more messages the request fails with COMPLETE_CONTEXT_EXCEEDS_MESSAGE_LIMIT."
    )
    max_input_tokens: Optional[int] = Field(
        default=None, ge=1,
        description="Token budget of the conversation, carried by the chat and applied once by "
                    "magic-llm's ModelChat when the request is sent: whole older turns are left "
                    "out; system messages and the current turn are always sent, and when they "
                    "alone exceed it the request fails with COMPLETE_CONTEXT_EXCEEDS_TOKEN_LIMIT. "
                    "When None and legacy memory.max_input_tokens is set, falls back to legacy value."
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

    # Parsed PDF cache connection. Prefer server environment references in saved graphs.
    file_cache_redis: Optional[dict[str, Any]] = Field(
        default=None,
        description="Redis PDF cache: {url_env: 'REDIS_URL', ttl_seconds: 86400}; "
                    "headless callers can supply url or Redis host/port/db settings."
    )
    file_cache_ttl_seconds: int = Field(default=86400, ge=1)
