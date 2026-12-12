"""A scripted model provider: graphs run end to end with no network.

``ScriptedProvider().installed()`` replaces the MagicLLM class the ``client``
node constructs. Every client the graph makes is recorded with its constructor
arguments, and every provider request with its messages, tool definitions and
options. Requests are answered with fixed text (streamed in pieces when the
llm streams).
"""
from __future__ import annotations

import copy
from contextlib import contextmanager
from typing import Any, Iterator, Sequence
from unittest.mock import patch

from magic_llm import MagicLLM
from magic_llm.model.ModelChatResponse import Choice, Message, ModelChatResponse
from magic_llm.model.ModelChatStream import ChatCompletionModel, ChoiceModel, DeltaModel


class _Engine:
    engine = 'openai'
    engine_name = 'openai'

    def __init__(self, provider: 'ScriptedProvider', model: str) -> None:
        self._provider = provider
        self.model = model

    def _record(self, chat: Any, kwargs: dict) -> None:
        messages = chat.get_messages() if hasattr(chat, 'get_messages') else chat
        tools = kwargs.get('tools') or []
        self._provider.requests.append({
            'model': self.model,
            'messages': copy.deepcopy(messages),
            'tools': copy.deepcopy(list(tools)),
            'options': {key: copy.deepcopy(value) for key, value in kwargs.items() if key != 'tools'},
        })

    async def async_generate(self, chat: Any, **kwargs: Any) -> ModelChatResponse:
        self._record(chat, kwargs)
        return ModelChatResponse(
            id='scripted', object='chat.completion', created=0, model=self.model,
            choices=[Choice(index=0, message=Message(role='assistant', content=self._provider.text),
                            finish_reason='stop')])

    async def async_stream_generate(self, chat: Any, **kwargs: Any):
        self._record(chat, kwargs)
        for index, piece in enumerate(self._provider.stream):
            yield ChatCompletionModel(
                id=f'scripted-{index}', model=self.model,
                choices=[ChoiceModel(index=0, delta=DeltaModel(content=piece), logprobs=None, finish_reason=None)])


class _Client:
    """Stands in for a MagicLLM instance; the agent loop is MagicLLM's own."""

    run_agent_async = MagicLLM.run_agent_async
    run_agent_stream_async = getattr(MagicLLM, 'run_agent_stream_async', None)
    _task_executor = None

    def __init__(self, provider: 'ScriptedProvider', model: str) -> None:
        self.model = model
        self.llm = _Engine(provider, model)


class ScriptedProvider:
    def __init__(self, text: str = 'scripted answer', stream: Sequence[str] = ('scripted ', 'answer')) -> None:
        self.text = text
        self.stream = tuple(stream)
        self.clients: list[dict] = []   # constructor keyword arguments, one per client built
        self.requests: list[dict] = []  # provider requests, in order

    @property
    def tool_names(self) -> list[list[str]]:
        """The tool names each request offered, in the order the provider saw them."""
        return [[tool['function']['name'] for tool in request['tools']] for request in self.requests]

    @contextmanager
    def installed(self) -> Iterator['ScriptedProvider']:
        def construct(**kwargs: Any) -> _Client:
            self.clients.append(copy.deepcopy(kwargs))
            return _Client(self, str(kwargs.get('model') or 'scripted'))

        with patch('magic_agents.node_system.NodeClientLLM.MagicLLM', side_effect=construct):
            yield self
