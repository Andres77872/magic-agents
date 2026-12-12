# `chat`

## Purpose

Build or reuse a `ModelChat` transcript for downstream LLM generation. NodeChat composes messages from five merge slots, puts them in the request order (see [Message order](#message-order)) and yields the assembled chat, carrying its optional budgets, to downstream nodes (typically an `llm` node).

**Explicit boundary**: Conversation STM (short-term memory) budgets are set on NodeChat (or on an llm without a chat) and applied by magic-llm's `ModelChat` when the request is sent. NodeMemory handles insights and punctual memory data only — it does **not** manage conversation messages or interactions. If you need per-turn message count limits or token budget enforcement, configure STM fields on the chat node (see [STM Windowing](#stm-windowing)).

## Runtime class

- `NodeChat`
- model: `ChatNodeModel`

## Version 2

Graph JSON version 2 edges use these port names ([GRAPH_FORMAT_V2.md](../wiki/GRAPH_FORMAT_V2.md)). The `handle…` names elsewhere on this page are the internal names that version 1 graphs used; `build()` translates.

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
| Input | `handle_user_files` | Extracted file content, optionally paired with a page/image reference. |
| Input | `handle_user_images` | User image content for multimodal message attachment. |
| Output | `handle_chat_output` | Assembled `ModelChat` with windowed messages. Canonical output. |

### Handle aliases

Handle names are configurable via the `handles` dict on `ChatNodeModel`. The following aliases are supported:

| Handle Key | Aliases (in precedence order) | Default |
|------------|------------------------------|---------|
| `system_context` | `system` | `handle-system-context` |
| `user_message` | `message` | `handle_user_message` |
| `messages` | — | `handle_messages` |
| `user_files` | `files` | `handle_user_files` |
| `user_images` | `images` | `handle_user_images` |
| `output` | `chat` | `handle_chat_output` |

Example override:
```json
{
  "id": "chat",
  "type": "chat",
  "data": {
    "handles": {
      "user_message": "custom-user-msg",
      "system_context": "custom-system"
    }
  }
}
```

## Model fields

### `ChatNodeModel` — all fields

| Field | Type | Required | Default | Constraints | Description |
|-------|------|----------|---------|-------------|-------------|
| `session_id` | `string` or `null` | No | `null` | — | Thread/conversation ID for persistence. Backend-authoritative — injected by backend, not from JSON config. |
| `session_required` | `boolean` | No | `false` | — | If `true`, enforce session presence (auto-create fallback). |
| `history_messages` | `array` or `null` | No | `null` | — | Backend-injected persisted + runtime messages (Slot 1). Populated by backend via `build()` call, NOT from JSON config. In the top graph `build(..., history_messages=...)` sets it (a version 1 graph could also write it); in a subgraph, the inner node's `history` input does (empty when not wired). An llm without a chat node takes the conversation from the chat input's `history` output wired to its `chat` input. |
| `custom_messages` | `array` or `null` | No | `null` | — | Pre-user context injection (Slot 3). Array of message dicts with `role`/`content`. Its `system` messages go before the history, the others after it, each in their order (see [Message order](#message-order)). |
| `messages_append_mode` | `boolean` | No | `false` | — | When `false` (legacy REPLACE mode), runtime messages in Slot 2 overwrite history. When `true` (APPEND mode), runtime messages extend history. |
| `message` | `string` or `null` | No | `null` | — | Legacy field kept for backward compatibility. Not the primary input — use `handle_user_message` instead. |
| `memory` | `object` or `null` | No | `null` | — | Legacy memory dict. **DEPRECATED** for `max_input_tokens`. Supports fallback: if `memory.max_input_tokens` is set and the new first-class `max_input_tokens` is not, the legacy value is used (with a deprecation warning). **The legacy `memory.stm` key is deprecated and ignored. Use `max_messages` instead.** Other keys (`ltm`, etc.) are out of scope and not part of this cleanup. |
| `handles` | `object` or `null` | No | `null` | — | Handle name overrides (see [Handle aliases](#handle-aliases)). |
| `max_messages` | `int` or `null` | No | `null` | `>= 1` | Most messages other than system messages a request carries, the current user message included. Carried by the chat and applied when the request is sent (see [STM Windowing](#stm-windowing)). |
| `max_input_tokens` | `int` or `null` | No | `null` | `>= 1` | Token budget of the conversation. The chat carries it on its `ModelChat`, which applies it once when the request is sent (see [Token budget](#token-budget)). When `null` and legacy `memory.max_input_tokens` is set, falls back to the legacy value with a deprecation warning. |
| `truncation_strategy` | `string` | No | `"tail"` | `"tail"` or `"token_budget"` | `"tail"` = the `max_messages` window, then the token budget when the request is sent. `"token_budget"` = the token budget alone (`max_messages` is not applied). |
| `model` | `string` or `null` | No | `null` | — | Usage/logging only. Does **not** affect windowing. Optional — purely informational. |
| `file_cache_redis` | `object` or `null` | No | `null` | — | Redis connection for caching parsed PDF attachments (`url_env`, `url`, or `host`/`port`/`db`); see [../chat-file-attachments.md](../chat-file-attachments.md). Requires the `redis` extra. |
| `file_cache_ttl_seconds` | `int` | No | `86400` | `>= 1` | TTL of cached parsed PDFs. |

### Backward compatibility

The STM fields are **additive with defaults**. Graphs that do not set `max_messages` or `max_input_tokens` send the whole conversation.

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
| **5** | `handle_user_message` input | `add_user_message()` (APPEND) | Current-turn user input — always the final slot. Supports multimodal content via `handle_user_images` and extracted attachments via `handle_user_files`. |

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

`handle_user_images` accepts image references (URL/data URL/bytes), including a
JSON-encoded list. All image references are attached to the current-turn user
message.

`handle_user_files` accepts raw file descriptors (`name`, `mime_type`,
`data` as a data URL), which are decoded and parsed by the attachment
processor (UTF-8 `.md`/`.txt` and `.pdf`, at most 4 per turn; see
[../chat-file-attachments.md](../chat-file-attachments.md)), and
provider-neutral extracted descriptors: a `[text, image]` pair or a mapping
with `text`/`content` and an optional `image`/`url`/`image_url`. Extracted file
messages are inserted immediately before the current-turn user message. For
backward compatibility, legacy `[text, image]` descriptors routed through
`handle_user_images` remain valid.

Images and files can be combined in one turn; both attach to the current user
message. Within `handle_user_images`, mixing image references with legacy file
descriptors is rejected. Invalid attachment shapes produce a `ValidationError`
debug event and no chat output.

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
  "nodes": [
    {"id": "input", "type": "user_input", "data": {}},
    {"id": "codex", "type": "codex", "data": {"codex_entries": []}},
    {"id": "client", "type": "client", "data": {"engine": "openai"}},
    {"id": "chat", "type": "chat", "data": {}},
    {"id": "answer", "type": "llm", "data": {}},
    {"id": "end", "type": "end"}
  ],
  "edges": [
    {"source": "input", "target": "codex", "sourceHandle": "handle_user_message", "targetHandle": "handle_codex_input"},
    {"source": "codex", "target": "chat", "sourceHandle": "handle_user_message", "targetHandle": "handle_user_message"},
    {"source": "client", "target": "answer", "sourceHandle": "handle-client-provider", "targetHandle": "handle-client-provider"},
    {"source": "chat", "target": "answer", "sourceHandle": "handle_chat_output", "targetHandle": "handle-chat"},
    {"source": "answer", "target": "end", "sourceHandle": "handle_generated_content", "targetHandle": "handle_flow_input"}
  ]
}
```

### Chat without Codex

```json
{
  "nodes": [
    {"id": "input", "type": "user_input", "data": {}},
    {"id": "client", "type": "client", "data": {"engine": "openai"}},
    {"id": "chat", "type": "chat", "data": {}},
    {"id": "answer", "type": "llm", "data": {}},
    {"id": "end", "type": "end"}
  ],
  "edges": [
    {"source": "input", "target": "chat", "sourceHandle": "handle_user_message", "targetHandle": "handle_user_message"},
    {"source": "client", "target": "answer", "sourceHandle": "handle-client-provider", "targetHandle": "handle-client-provider"},
    {"source": "chat", "target": "answer", "sourceHandle": "handle_chat_output", "targetHandle": "handle-chat"},
    {"source": "answer", "target": "end", "sourceHandle": "handle_generated_content", "targetHandle": "handle_flow_input"}
  ]
}
```

### Chat with NodeMemory (memory → chat wiring)

```json
{
  "nodes": [
    {"id": "input", "type": "user_input", "data": {}},
    {"id": "memory-1", "type": "memory", "data": {"memory_entries": []}},
    {"id": "client", "type": "client", "data": {"engine": "openai"}},
    {"id": "chat", "type": "chat", "data": {}},
    {"id": "answer", "type": "llm", "data": {}},
    {"id": "end", "type": "end"}
  ],
  "edges": [
    {"source": "input", "target": "memory-1", "sourceHandle": "handle_user_message", "targetHandle": "handle_memory_input"},
    {"source": "memory-1", "target": "chat", "sourceHandle": "handle_memory_output", "targetHandle": "handle_user_message"},
    {"source": "client", "target": "answer", "sourceHandle": "handle-client-provider", "targetHandle": "handle-client-provider"},
    {"source": "client", "target": "memory-1", "sourceHandle": "handle-client-provider", "targetHandle": "handle-client-provider"},
    {"source": "chat", "target": "answer", "sourceHandle": "handle_chat_output", "targetHandle": "handle-chat"},
    {"source": "answer", "target": "end", "sourceHandle": "handle_generated_content", "targetHandle": "handle_flow_input"}
  ]
}
```

### Chat with STM windowing

```json
{
  "nodes": [
    {"id": "input", "type": "user_input", "data": {}},
    {"id": "client", "type": "client", "data": {"engine": "openai"}},
    {"id": "chat", "type": "chat", "data": {
      "max_messages": 10,
      "max_input_tokens": 32000,
      "truncation_strategy": "tail"
    }},
    {"id": "answer", "type": "llm", "data": {}},
    {"id": "end", "type": "end"}
  ],
  "edges": [
    {"source": "input", "target": "chat", "sourceHandle": "handle_user_message", "targetHandle": "handle_user_message"},
    {"source": "client", "target": "answer", "sourceHandle": "handle-client-provider", "targetHandle": "handle-client-provider"},
    {"source": "chat", "target": "answer", "sourceHandle": "handle_chat_output", "targetHandle": "handle-chat"},
    {"source": "answer", "target": "end", "sourceHandle": "handle_generated_content", "targetHandle": "handle_flow_input"}
  ]
}
```

## Out of Scope (Not Part of This Change)

The following are explicitly **not** part of this STM windowing change:

- `session_required` enforcement — unrelated to STM windowing; P2 priority.
- `middle` truncation strategy — adds complexity with limited use cases; deferred.
- Role preservation flags — system messages and the current turn are always sent; not configurable.
- NodeMemory interaction protocol — NodeMemory handles insights/memory, not conversation messages.
- `max_image_tokens` / multimodal budget — P3 priority; existing `ModelChat.get_messages()` serves as fallback.
- `memory` dict field removal — deprecation only; removal deferred to the next major version.
