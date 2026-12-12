"""Resolution of server environment variables named by agent graphs.

A graph names a server environment variable with ``{{env.NAME}}`` (client
``api_info``/``extra_data``, Fetch request fields, MCP and Chat-cache connection
settings, and a named input's ``default``, an :class:`EnvReference` resolved
only in a Fetch request field it reaches) or with a Chat node's
``file_cache_redis.url_env``. The graph author
chooses the name, so every such lookup goes through :func:`read_env`, which
refuses reserved names.

Reserved names are the host's own secrets (database, cache, internal service
credentials) that no graph needs. Every other variable, such as a provider or
tool key the graph is meant to use, resolves as before. A host reserves names
with :func:`reserve_env_names` and operators add more through the
``MAGIC_AGENTS_RESERVED_ENV`` variable (names or ``*``/``?`` glob patterns,
separated by commas or whitespace). Both can only add to the list. Matching
ignores case.
"""
import logging
import os
import re
import threading
from fnmatch import fnmatchcase
from functools import lru_cache
from typing import Any, Iterable


logger = logging.getLogger(__name__)


ENV_PLACEHOLDER_PATTERN = re.compile(r"\{\{\s*env\.([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")

RESERVED_ENV_SETTING = "MAGIC_AGENTS_RESERVED_ENV"

_PATTERN_SYNTAX = re.compile(r"[A-Za-z0-9_*?]+")
_registration_lock = threading.Lock()
_registered_patterns: frozenset[str] = frozenset({RESERVED_ENV_SETTING})


class ReservedEnvVariableError(ValueError):
    """A graph named an environment variable the host reserves for itself."""

    def __init__(self, name: str):
        self.name = name
        super().__init__(f"Environment variable '{name}' is reserved and cannot be resolved by an agent graph")


def _normalized_patterns(patterns: Iterable[str]) -> frozenset[str]:
    normalized = set()
    for pattern in patterns:
        if not isinstance(pattern, str) or not _PATTERN_SYNTAX.fullmatch(pattern.strip()):
            raise ValueError(f"Invalid reserved environment variable pattern: {pattern!r}")
        normalized.add(pattern.strip().upper())
    return frozenset(normalized)


def reserve_env_names(*patterns: str) -> None:
    """Reserve environment variable names or glob patterns for the host.

    Graphs can never resolve a reserved variable. Reservations last for the
    process and cannot be removed.
    """
    added = _normalized_patterns(patterns)
    global _registered_patterns
    with _registration_lock:
        _registered_patterns = _registered_patterns | added


@lru_cache(maxsize=8)
def _patterns_from_setting(raw: str) -> frozenset[str]:
    # An entry that is not a valid name or pattern is kept as written: it can
    # match nothing, but it never stops the rest of the list from applying.
    return frozenset(token.upper() for token in re.split(r"[\s,]+", raw) if token)


def reserved_env_patterns() -> frozenset[str]:
    """Every reserved name and pattern, including ``MAGIC_AGENTS_RESERVED_ENV``."""
    return _registered_patterns | _patterns_from_setting(os.environ.get(RESERVED_ENV_SETTING, ""))


def is_reserved_env_name(name: str) -> bool:
    candidate = name.upper()
    return any(fnmatchcase(candidate, pattern) for pattern in reserved_env_patterns())


def read_env(name: str) -> str:
    """Return a graph-named environment variable, or ``""`` when it is unset.

    Raises :class:`ReservedEnvVariableError` for a reserved name. Only the name
    is logged, never a value.
    """
    if is_reserved_env_name(name):
        logger.warning("Refused graph access to reserved environment variable '%s'", name)
        raise ReservedEnvVariableError(name)
    return os.environ.get(name, "")


def find_reserved_env_placeholders(value: Any) -> list[str]:
    """Reserved names referenced by ``{{env.NAME}}`` anywhere in a JSON-like value.

    Lets a host reject a graph before running it. Resolution enforces the same
    rule on its own, so this is an early check, not the boundary.
    """
    found: set[str] = set()

    def _walk(item: Any) -> None:
        if isinstance(item, str):
            found.update(name for name in ENV_PLACEHOLDER_PATTERN.findall(item) if is_reserved_env_name(name))
        elif isinstance(item, dict):
            for key, child in item.items():
                _walk(key)
                _walk(child)
        elif isinstance(item, (list, tuple)):
            for child in item:
                _walk(child)

    _walk(value)
    return sorted(found)


def resolve_env_string(value: str) -> str:
    """Resolve {{env.VAR_NAME}} placeholders inside a string.

    Raises :class:`ReservedEnvVariableError` when a placeholder names a reserved
    variable.
    """

    def _replace(match: re.Match) -> str:
        var_name = match.group(1)
        val = read_env(var_name)
        if not val:
            logger.warning(
                "Environment variable '%s' is not set; '{{env.%s}}' resolved to empty string",
                var_name,
                var_name,
            )
        return val

    return ENV_PLACEHOLDER_PATTERN.sub(_replace, value)


def resolve_env_placeholders(value: Any) -> Any:
    """Recursively resolve env placeholders in nested JSON-like values.

    Only {{env.VAR_NAME}} placeholders are resolved. All other Jinja-style
    runtime placeholders (for example {{handle_fetch_input}}) are preserved.
    """
    if isinstance(value, str):
        return resolve_env_string(value)
    if isinstance(value, list):
        return [resolve_env_placeholders(item) for item in value]
    if isinstance(value, dict):
        return {key: resolve_env_placeholders(item) for key, item in value.items()}
    return value


class EnvReference(str):
    """Graph-authored text that holds ``{{env.NAME}}`` placeholders.

    A named input's ``default`` is written by the graph, like a node's own
    fields: its strings with a placeholder become ``EnvReference``. As text
    it is exactly what the graph wrote, so prompts, templates, outputs, Hook
    snapshots and run records see the placeholder, never the env value. A
    connection setting that receives it unchanged resolves it: a fetch request
    field on an input handle (``url``, ``headers``, ``data``, ``json_data``).
    Any change on the way (a template, a concatenation, a JSON round trip)
    gives plain text, which is data and is never resolved.
    """

    __slots__ = ()

    def resolve(self) -> str:
        return resolve_env_string(str(self))


def mark_env_references(value: Any) -> Any:
    """A graph-authored value with its env-placeholder strings marked as :class:`EnvReference`."""
    if isinstance(value, str):
        return EnvReference(value) if ENV_PLACEHOLDER_PATTERN.search(value) else value
    if isinstance(value, list):
        return [mark_env_references(item) for item in value]
    if isinstance(value, dict):
        return {key: mark_env_references(item) for key, item in value.items()}
    return value


def resolve_env_references(value: Any, record=None) -> Any:
    """Resolve the :class:`EnvReference` strings of a connection setting's value.

    Other strings are data and stay as they are. ``record`` is called with
    each resolved value (to scrub it from diagnostics). Raises
    :class:`ReservedEnvVariableError` for a reserved name.
    """
    if isinstance(value, EnvReference):
        resolved = value.resolve()
        if record is not None:
            record(resolved)
        return resolved
    if isinstance(value, list):
        return [resolve_env_references(item, record) for item in value]
    if isinstance(value, dict):
        return {key: resolve_env_references(item, record) for key, item in value.items()}
    return value


# MCP server settings that carry connection credentials. Client and Fetch nodes
# resolve their own credential fields when they run.
_MCP_CONNECTION_FIELDS = ("command", "args", "env", "cwd", "url", "headers")


def resolve_connection_placeholders(nodes: Any) -> Any:
    """Resolve {{env.VAR_NAME}} only in node connection settings.

    Placeholders are secrets for the platform's own connections (LLM clients,
    HTTP fetches, MCP servers). They are never resolved in text, prompts,
    templates or constants, where the resolved value would be echoed back to the
    graph author and leak the server's environment.

    Returns a new list; the caller's node dicts are not modified.
    """
    if not isinstance(nodes, list):
        return nodes

    resolved_nodes = []
    for node in nodes:
        data = node.get("data") if isinstance(node, dict) else None
        servers = data.get("servers") if isinstance(data, dict) and node.get("type") == "mcp" else None
        if not isinstance(servers, list):
            resolved_nodes.append(node)
            continue

        resolved_servers = [
            {
                key: resolve_env_placeholders(value) if key in _MCP_CONNECTION_FIELDS else value
                for key, value in server.items()
            } if isinstance(server, dict) else server
            for server in servers
        ]
        resolved_nodes.append({**node, "data": {**data, "servers": resolved_servers}})
    return resolved_nodes
