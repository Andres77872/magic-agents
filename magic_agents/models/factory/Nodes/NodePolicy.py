"""``data.policy``: the per-node timeout, retry and failure handling every node type takes.

One shape for all node types (docs/wiki/NODE_POLICY.md)::

    "policy": {
        "timeout": 30,
        "retry": {"max_attempts": 3, "backoff_s": 1, "backoff_multiplier": 2, "on": ["rate_limit"]},
        "on_error": "fail" | "skip" | "route" | {"fallback": {"<output port>": <value>}}
    }

The runtime applies it through the lifecycle layer that runs Hook controls
(``magic_agents.hooks.invocation_control``): a retried or recovered failure is
the same typed outcome an ``onError`` Hook sees and can replace.
"""
from __future__ import annotations

from typing import Any, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator

# The failures a retry may repeat. Each names typed failures whose source says
# the operation did not complete (``retryable: true``); see ``retry_class``.
RETRY_CLASSES = ('rate_limit', 'timeout', 'unavailable')
RetryClass = Literal['rate_limit', 'timeout', 'unavailable']

# Typed failure codes (magic-agents and magic-llm) by retry class.
_CODE_CLASSES = {
    'NODE_TIMEOUT': 'timeout',
    'NETWORK_ERROR': 'unavailable',
    'PROVIDER_RATE_LIMITED': 'rate_limit',
    'PROVIDER_TIMEOUT': 'timeout',
    'PROVIDER_UNAVAILABLE': 'unavailable',
}


class RetryPolicy(BaseModel):
    """Run the node again after a failure of a listed class."""

    model_config = ConfigDict(extra='forbid')

    max_attempts: int = Field(ge=2, description='Attempts in all, the first one included.')
    backoff_s: float = Field(default=1.0, ge=0, description='Seconds to wait before the first retry.')
    backoff_multiplier: float = Field(default=2.0, ge=1, description='Each later wait is the previous one times this.')
    max_backoff_s: Optional[float] = Field(default=None, gt=0, description='The longest single wait; unset, no cap.')
    on: list[RetryClass] = Field(default_factory=lambda: list(RETRY_CLASSES),
                                 description='The failure classes to retry: rate_limit, timeout, unavailable.')
    statuses: Optional[list[int]] = Field(
        default=None, min_length=1,
        description=('HTTP statuses to retry (100-599). Set, an HTTP failure is retried only when its status is '
                     'listed; other failures (network, timeout, provider) still by their class in on.'))

    @model_validator(mode='after')
    def something_to_retry(self):
        if not self.on and not self.statuses:
            raise ValueError('a retry needs failure classes in on or HTTP statuses in statuses')
        if self.statuses is not None and any(not 100 <= status <= 599 for status in self.statuses):
            raise ValueError('statuses are HTTP statuses, 100 to 599')
        return self

    def covers(self, error: Any) -> bool:
        """Whether a failed attempt's typed error (``{code, retryable, details}``) is retried."""
        kind = retry_class(error)
        if kind is None:
            return False
        if self.statuses is not None and error.get('code') == 'HTTP_ERROR':
            details = error.get('details') if isinstance(error.get('details'), dict) else {}
            return details.get('http_status') in self.statuses
        return kind in self.on

    def wait(self, retry: int) -> float:
        """Seconds to wait before retry number ``retry`` (1 for the first)."""
        seconds = self.backoff_s * self.backoff_multiplier ** (retry - 1)
        return min(seconds, self.max_backoff_s) if self.max_backoff_s is not None else seconds


class FallbackPolicy(BaseModel):
    """A failed node delivers these outputs instead: ``{output port: value}``."""

    model_config = ConfigDict(extra='forbid')

    fallback: dict[str, Any] = Field(min_length=1)


class NodePolicy(BaseModel):
    model_config = ConfigDict(extra='forbid')

    timeout: Optional[float] = Field(default=None, gt=0,
                                     description='Seconds one attempt of the node may run; then it fails with NODE_TIMEOUT.')
    retry: Optional[RetryPolicy] = None
    on_error: Union[Literal['fail', 'skip', 'route'], FallbackPolicy] = Field(
        default='fail',
        description=('What a failure does once retries and onError Hooks are done: fail (the run fails), skip (the '
                     'node is skipped and the run goes on), route (the typed error goes out of the error port) or '
                     '{"fallback": {port: value}} (the node delivers these outputs).'))

    @property
    def changes_outcome(self) -> bool:
        """Whether the policy can retry or replace a failure (the node's output then waits for its outcome)."""
        return self.retry is not None or self.on_error != 'fail'

    @property
    def routes_errors(self) -> bool:
        return self.on_error == 'route'


def retry_class(error: Any) -> Optional[str]:
    """The retry class of a typed failure (``{code, retryable, details}``), or None.

    Only a failure its source typed ``retryable: true`` has one. A provider
    failure carries magic-llm's own class (``details.retry_class``, from
    ``ProviderFailure.retry_class``). Otherwise: HTTP 429 is ``rate_limit``;
    HTTP 408/504 and ``NODE_TIMEOUT`` are ``timeout``; other HTTP 5xx and
    network errors are ``unavailable``.
    """
    if not isinstance(error, dict) or error.get('retryable') is not True:
        return None
    details = error.get('details') if isinstance(error.get('details'), dict) else {}
    if details.get('retry_class') in RETRY_CLASSES:
        return details['retry_class']
    code = error.get('code')
    if code == 'HTTP_ERROR':
        details = error.get('details') if isinstance(error.get('details'), dict) else {}
        status = details.get('http_status')
        if status == 429:
            return 'rate_limit'
        if status in (408, 504):
            return 'timeout'
        return 'unavailable' if isinstance(status, int) and status >= 500 else None
    return _CODE_CLASSES.get(code)
