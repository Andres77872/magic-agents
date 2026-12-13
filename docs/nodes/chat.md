# `chat`

## Purpose

Build or reuse a `ModelChat` transcript for downstream LLM generation. NodeChat composes messages from five merge slots, puts them in the request order (see [Message order](#message-order)) and yields the assembled chat, carrying its optional budgets, to downstream nodes (typically an `llm` node).

**Explicit boundary**: Conversation STM (short-term memory) budgets are set on NodeChat (or on an llm without a chat) and applied by magic-llm's `ModelChat` when the request is sent. NodeMemory handles insights and punctual memory data only — it does **not** manage conversation messages or interactions. If you need per-turn message count limits or token budget enforcement, configure STM fields on the chat node (see [STM Windowing](#stm-windowing)).

## Runtime class

- `NodeChat`
- model: `ChatNodeModel`

## Version 2

Use the [public port names](../wiki/GRAPH_FORMAT_V2.md#ports) below in graph JSON. Names beginning with `handle` elsewhere on this page describe internal events.

| Direction | Port | Type | Notes |
| --- | --- | --- | --- |
| in | `system` | TEXT |  |
| in | `message` | TEXT |  |
| in | `messages` | MESSAGES |  |
| in | `files` | FILE |  |
| in | `images` | IMAGE |  |
| out | `chat` | MESSAGES |  |

`message` and `memory` are not version 2 fields (`build()` fills the message; `memory.max_input_tokens` is `max_input_tokens`). A model role binding may set `max_messages`, `max_input_tokens` and `truncation_strategy`.

## Default handles

| Direction | Handle | Description |
|-----------|--------|-------------|
| Input | `handle-system-context` | System context message — the first message of the chat (Slot 4). |
| Input | `handle_user_message` | Current-turn user message — appended last (Slot 5). |
| Input | `handle_messages` | Runtime messages list — appended or replaces history (Slot 2). |
| Input | `handle_user_files` | Up to four attachments with a name, MIME type and base64 data URL. |
| Input | `handle_user_images` | User image content for multimodal message attachment. |
| Output | `handle_chat_output` | Assembled `ModelChat` with windowed messages. Canonical output. |

## Model fields

### `ChatNodeModel` — all fields

| Field | Type | Required | Default | Constraints | Description |
|-------|------|----------|---------|-------------|-------------|
| `session_id` | `string` or `null` | No | `null` | — | Thread/conversation ID for persistence. Backend-authoritative — injected by backend, not from JSON config. |
| `session_required` | `boolean` | No | `false` | — | Stored metadata. The request controls conversation persistence. |
| `history_messages` | `array` or `null` | No | `null` | — | Initial context. The run supplies history to root Chat nodes. In a child flow it comes from the parent’s `history` input. |
| `custom_messages` | `array` or `null` | No | `null` | — | Pre-user context injection (Slot 3). Array of message dicts with `role`/`content`. Its `system` messages go before the history, the others after it, each in their order (see [Message order](#message-order)). |
| `messages_append_mode` | `boolean` | No | `false` | — | When `false` (legacy REPLACE mode), runtime messages in Slot 2 overwrite history. When `true` (APPEND mode), runtime messages extend history. |
| `max_messages` | `int` or `null` | No | `null` | `>= 1` | Most messages other than system messages a request carries, the current user message included. Carried by the chat and applied when the request is sent (see [STM Windowing](#stm-windowing)). |
| `max_input_tokens` | `int` or `null` | No | `null` | `>= 1` | Token budget of the conversation. The chat carries it on its `ModelChat`, which applies it once when the request is sent (see [Token budget](#token-budget)). When `null` and legacy `memory.max_input_tokens` is set, falls back to the legacy value with a deprecation warning. |
| `truncation_strategy` | `string` | No | `"tail"` | `"tail"` or `"token_budget"` | `"tail"` = the `max_messages` window, then the token budget when the request is sent. `"token_budget"` = the token budget alone (`max_messages` is not applied). |
| `model` | `string` or `null` | No | `null` | — | Usage/logging only. Does **not** affect windowing. Optional — purely informational. |
| `file_cache_redis` | `object` or `null` | No | `null` | — | Redis connection for caching parsed PDF attachments (`url_env`, `url`, or `host`/`port`/`db`); see [../chat-file-attachments.md](../chat-file-attachments.md). Requires the `redis` extra. |
| `file_cache_ttl_seconds` | `int` | No | `86400` | `>= 1` | TTL of cached parsed PDFs. |

## 5-Slot Merge Order

NodeChat assembles the final message list by merging messages from five ordered slots. Each slot is processed sequentially:

```
Slot 1: history_messages (backend-injected)   ← base message list
  ↓
Slot 2: runtime handle_messages input          ← APPEND or REPLACE (per messages_append_mode)
  ↓
Slot 3: custom_messages from config            ← APPEND
  ↓
Slot 4: system context (INSERT at index 0)     ← from handle-system-context input
  ↓
Slot 5: user message (APPEND)                  ← from handle_user_message input
  ↓
systems_first                                  ← every system message first (see Message order)
  ↓
yield self.yield_static(self.chat, ...)        ← ModelChat carrying max_messages and max_input_tokens
```

### Slot details

| Slot | Source | Operation | Description |
|------|--------|-----------|-------------|
| **1** | `data.history_messages` | Copy to `base_messages` | Backend-authoritative persisted + runtime history. Copy avoids mutation of original. |
| **2** | `handle_messages` input | `extend()` (APPEND) or replace (REPLACE) | Runtime messages from upstream node. Mode controlled by `messages_append_mode` field. |
| **3** | `data.custom_messages` | `extend()` (always APPEND) | Config-level messages appended after history + runtime. |
| **4** | `handle-system-context` input | `set_system()` (INSERT at index 0) | System context message inserted at the beginning of the message list. |
| **5** | `handle_user_message` input | `add_user_message()` (APPEND) | Current-turn user input — always the final slot. Supports multimodal content via `handle_user_images` and file attachments via `handle_user_files`. |

### Message order

The chat the node outputs, and so the request, is in this order:

1. **System messages**: the `handle-system-context` input, then the `system` messages
   of the history (Slot 1), of the runtime messages (Slot 2) and of `custom_messages`
   (Slot 3), each in its order.
2. **The conversation**: every other message of the history and the runtime messages,
   then the other `custom_messages`, each in its order.
3. **The current turn**: the messages of its files, then the user message (with its
   images).

Every `system` message is moved first, wherever its slot put it; nothing else moves, so
the conversation keeps its order. This holds with or without a window. It applies to a
`system` message the caller put in the middle of `history_messages` too: it is sent
with the others, before the conversation. Only the `system` role moves. A `developer`
message that already leads the request, with nothing but `system` and `developer`
messages before it, stays with the instructions in the order it was sent; a
`developer` message inside the conversation (or any other role) keeps its place. An llm fed by the chat puts its own
`system` input before these and its `message` input after them (see
[llm.md](llm.md#the-conversation)).

For example, with the system input `SI`, `custom_messages`
`[system S, assistant C]`, the history `[user u1, assistant a1]` and the message `now`:
`[system SI, system S, user u1, assistant a1, assistant C, user now]`.

This is the order the chat node's windowing step produced before the windows moved to
magic-llm (it moved every system message first whenever `max_messages` or
`max_input_tokens` was set). A chat without a window used to keep a system message of
`custom_messages` after the history, and a caller's system message where it was.

### Image and file inputs

Wire the `images` port to image references such as URLs, data URLs or bytes.
Chat attaches these to the current user message.

Wire `files` to a list of [file attachments](../chat-file-attachments.md).
Each attachment carries its `name`, `mime_type` and a base64 data URL in
`data`. Chat inserts the parsed documents immediately before the user message,
in their original order. It accepts up to four UTF-8 Markdown, plain text or PDF
files in a turn. You can send files alone or together with images and a prompt.

An inline text object or a text and image pair fails validation. Use `message`
for prompt text and `images` for image references.

## STM Windowing

Two budgets bound the conversation a model receives. The chat node keeps every message
and passes both to the `ModelChat` it outputs; every magic-llm engine sends
`ModelChat.get_messages()`, which applies them once, when the request is sent. No message
is ever shortened.

| Field | Counts | Over it |
|-------|--------|---------|
| `max_messages` | Every message but system ones, the current user message included. | Whole older turns are left out. |
| `max_input_tokens` | The estimated tokens of the whole request (magic-llm's one token count). | Whole older turns are left out. |
| `truncation_strategy` | — | `"tail"` = both. `"token_budget"` = the token budget alone (`max_messages` is not passed on). |

- A turn is a user message and every message after it up to the next user message, so a
  tool call and its results stay together. Turns are left out oldest first and the turns
  that remain are contiguous: a turn that does not fit whole is left out whole, and no
  older turn is kept after it. The request can therefore carry fewer messages than
  `max_messages`.
- System messages and the current turn (the last user message and everything after it)
  are always sent. When they alone exceed a budget, the request is refused before any
  provider call with `COMPLETE_CONTEXT_EXCEEDS_TOKEN_LIMIT` or
  `COMPLETE_CONTEXT_EXCEEDS_MESSAGE_LIMIT`; the llm node fails with that `error_code`.
- The windows move no message; they apply to the chat already in its
  [message order](#message-order) (system messages first). Since system messages are
  neither counted nor left out, that order does not change which other messages are sent.
- The current turn is the request's last user message. An llm that adds its own
  `message` input to the chat makes that message the current turn: it counts toward
  `max_messages`, and the chat's own current message becomes an older turn.
- In the agent loop the budgets are applied once, to the conversation the loop starts
  from; the loop's own tool exchanges are not windowed.

The count is an estimate (tiktoken); the provider's reported usage is the exact number.

Before this, `max_messages` was applied by the chat node itself, message by message
(moving system messages to the front was part of that step; it is now the chat's
[message order](#message-order), window or not): a turn could be cut (an older assistant reply
kept without its question), a tool exchange was kept even when it made the window larger
than N, an llm's own `message` input was added after the window and not counted, and the
chat's output held only the windowed messages.

### `max_input_tokens` precedence

When resolving `max_input_tokens` at runtime, NodeChat uses the following precedence:

1. **New first-class `max_input_tokens` field** on `ChatNodeModel` (if not `null`)
2. **Legacy `memory.max_input_tokens`** from the `memory` dict (if the dict exists and key is present) — a deprecation warning is logged
3. **`null`** (no token budget enforcement) if neither is set

### History reaches an llm only through a chat

`build(..., history_messages=...)` gives the run's history to chat nodes only. An llm
node has the history when a chat is wired to its `chat` input; an llm without one (an
auxiliary model, an llm inside a custom node) sends only its own system and message
inputs. A graph that continues with caller-run tool results passes them as history, so
it wires a chat node (see `library/examples/handoff_continuation.json`).

An llm may carry history written on the node itself (`data.history_messages`); its own
`max_messages` and `max_input_tokens` bound it the same way. There is no default window.

### Examples

**Message-count limit**:
```json
{
  "id": "chat",
  "type": "chat",
  "data": {
    "max_messages": 10
  }
}
```
Each request carries at most 10 non-system messages, the current user message included,
in whole turns. System messages are always sent and not counted.

**Token budget**:
```json
{
  "id": "chat",
  "type": "chat",
  "data": {
    "max_input_tokens": 32000
  }
}
```
Every message is kept on the chat; when the request is sent, whole older turns beyond the 32k budget are left out. The `model` field, if set, has no effect.

**Both**:
```json
{
  "id": "chat",
  "type": "chat",
  "data": {
    "max_messages": 20,
    "max_input_tokens": 64000
  }
}
```
At most 20 non-system messages and 64k tokens: whole older turns are left out until both hold.

### Example

Given `[user(1), assistant(tool_calls), tool, tool, user(2)]` and the current message
`user(3)` with `max_messages=3`: the current turn `[user(3)]`, then the turn `[user(2)]`
(2 messages); the turn `[user(1), assistant(tool_calls), tool, tool]` does not fit, so
it is left out whole: `[user(2), user(3)]`. With `max_messages=6` all six are sent.

## Diagnostics / Internal State

The following fields are exposed via `NodeChat._capture_internal_state()`:

| Field | Type | Description |
|-------|------|-------------|
| `max_messages` | `int` or `null` | Configured max non-system messages. |
| `max_input_tokens` | `int` or `null` | Configured (or legacy-resolved) max input tokens. |
| `truncation_strategy` | `str` | Current truncation strategy (`"tail"` or `"token_budget"`). |
| `message_window` | `int` or `null` | The `max_messages` the chat carries (`null` with `"token_budget"` or when unset). |
| `messages_count` | `int` | Messages on the chat (all of them: the window is applied when the request is sent). |

## Graph Wiring Examples

### Basic chat (with Codex)

```json
{
  "schema_version": 2,
  "nodes": [
    {"id": "input", "type": "user_input", "data": {}},
    {"id": "codex", "type": "codex", "data": {"codex_entries": []}},
    {"id": "client", "type": "client", "data": {"engine": "openai"}},
    {"id": "chat", "type": "chat", "data": {}},
    {"id": "answer", "type": "llm", "data": {"tool_manifest": true, "agent_config": {"builtin_todo_tools": true}}},
    {"id": "end", "type": "end"}
  ],
  "edges": [
    {"source": "input", "target": "codex", "sourceHandle": "message", "targetHandle": "input"},
    {"source": "codex", "target": "chat", "sourceHandle": "output", "targetHandle": "message"},
    {"source": "client", "target": "answer", "sourceHandle": "client", "targetHandle": "client"},
    {"source": "chat", "target": "answer", "sourceHandle": "chat", "targetHandle": "chat"},
    {"source": "answer", "target": "end", "sourceHandle": "content", "targetHandle": "input"}
  ]
}
```

### Chat without Codex

```json
{
  "schema_version": 2,
  "nodes": [
    {"id": "input", "type": "user_input", "data": {}},
    {"id": "client", "type": "client", "data": {"engine": "openai"}},
    {"id": "chat", "type": "chat", "data": {}},
    {"id": "answer", "type": "llm", "data": {"tool_manifest": true, "agent_config": {"builtin_todo_tools": true}}},
    {"id": "end", "type": "end"}
  ],
  "edges": [
    {"source": "input", "target": "chat", "sourceHandle": "message", "targetHandle": "message"},
    {"source": "client", "target": "answer", "sourceHandle": "client", "targetHandle": "client"},
    {"source": "chat", "target": "answer", "sourceHandle": "chat", "targetHandle": "chat"},
    {"source": "answer", "target": "end", "sourceHandle": "content", "targetHandle": "input"}
  ]
}
```

### Chat with NodeMemory (memory → chat wiring)

```json
{
  "schema_version": 2,
  "nodes": [
    {"id": "input", "type": "user_input", "data": {}},
    {"id": "memory-1", "type": "memory", "data": {"memory_entries": []}},
    {"id": "client", "type": "client", "data": {"engine": "openai"}},
    {"id": "chat", "type": "chat", "data": {}},
    {"id": "answer", "type": "llm", "data": {"tool_manifest": true, "agent_config": {"builtin_todo_tools": true}}},
    {"id": "end", "type": "end"}
  ],
  "edges": [
    {"source": "input", "target": "memory-1", "sourceHandle": "message", "targetHandle": "input"},
    {"source": "memory-1", "target": "chat", "sourceHandle": "output", "targetHandle": "message"},
    {"source": "client", "target": "answer", "sourceHandle": "client", "targetHandle": "client"},
    {"source": "client", "target": "memory-1", "sourceHandle": "client", "targetHandle": "client"},
    {"source": "chat", "target": "answer", "sourceHandle": "chat", "targetHandle": "chat"},
    {"source": "answer", "target": "end", "sourceHandle": "content", "targetHandle": "input"}
  ]
}
```

### Chat with STM windowing

```json
{
  "schema_version": 2,
  "nodes": [
    {"id": "input", "type": "user_input", "data": {}},
    {"id": "client", "type": "client", "data": {"engine": "openai"}},
    {"id": "chat", "type": "chat", "data": {"max_messages": 10, "max_input_tokens": 32000, "truncation_strategy": "tail"}},
    {"id": "answer", "type": "llm", "data": {"tool_manifest": true, "agent_config": {"builtin_todo_tools": true}}},
    {"id": "end", "type": "end"}
  ],
  "edges": [
    {"source": "input", "target": "chat", "sourceHandle": "message", "targetHandle": "message"},
    {"source": "client", "target": "answer", "sourceHandle": "client", "targetHandle": "client"},
    {"source": "chat", "target": "answer", "sourceHandle": "chat", "targetHandle": "chat"},
    {"source": "answer", "target": "end", "sourceHandle": "content", "targetHandle": "input"}
  ]
}
```

## Out of Scope (Not Part of This Change)

The following are explicitly **not** part of this STM windowing change:

- `middle` truncation strategy — adds complexity with limited use cases; deferred.
- Role preservation flags — system messages and the current turn are always sent; not configurable.
- NodeMemory interaction protocol — NodeMemory handles insights/memory, not conversation messages.
- `max_image_tokens` / multimodal budget — P3 priority; existing `ModelChat.get_messages()` serves as fallback.
- `memory` dict field removal — deprecation only; removal deferred to the next major version.
