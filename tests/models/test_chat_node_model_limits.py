"""Tests for ChatNodeModel STM field validation.

Phase 6.1: STM field validation tests per spec X2.

Tests cover:
- max_messages: valid values, zero rejection, negative rejection
- max_input_tokens: valid values, zero rejection
- truncation_strategy: valid literals ('tail', 'token_budget'), invalid rejection
- Default values: all None / 'tail' on no input
"""
import pytest
from pydantic import ValidationError

from magic_agents.models.factory.Nodes.ChatNodeModel import ChatNodeModel


class TestChatNodeModelStmFields:
    """Validation tests for ChatNodeModel STM windowing fields (spec X2)."""

    # ── max_messages validation ──────────────────────────────────────────

    def test_max_messages_invalid_zero(self):
        """X2: max_messages=0 rejected (ge=1)."""
        with pytest.raises(ValidationError) as exc_info:
            ChatNodeModel(max_messages=0)
        errors = exc_info.value.errors()
        assert len(errors) == 1
        assert errors[0]['loc'] == ('max_messages',)
        assert errors[0]['type'] == 'greater_than_equal'

    def test_max_messages_negative(self):
        """X2: max_messages=-5 rejected (ge=1)."""
        with pytest.raises(ValidationError) as exc_info:
            ChatNodeModel(max_messages=-5)
        errors = exc_info.value.errors()
        assert len(errors) == 1
        assert errors[0]['loc'] == ('max_messages',)
        assert errors[0]['type'] == 'greater_than_equal'

    # ── max_input_tokens validation ─────────────────────────────────────

    def test_max_input_tokens_invalid_zero(self):
        """X2: max_input_tokens=0 rejected (ge=1)."""
        with pytest.raises(ValidationError) as exc_info:
            ChatNodeModel(max_input_tokens=0)
        errors = exc_info.value.errors()
        assert len(errors) == 1
        assert errors[0]['loc'] == ('max_input_tokens',)
        assert errors[0]['type'] == 'greater_than_equal'

    # ── truncation_strategy validation ──────────────────────────────────

    def test_truncation_strategy_invalid(self):
        """X2: 'middle' rejected (Literal['tail', 'token_budget'])."""
        with pytest.raises(ValidationError) as exc_info:
            ChatNodeModel(truncation_strategy='middle')
        errors = exc_info.value.errors()
        assert len(errors) == 1
        assert errors[0]['loc'] == ('truncation_strategy',)
        assert errors[0]['type'] == 'literal_error'

    # ── Default values ──────────────────────────────────────────────────

    def test_default_values(self):
        """X2: All None / 'tail' on no input."""
        model = ChatNodeModel()
        assert model.max_messages is None
        assert model.max_input_tokens is None
        assert model.truncation_strategy == 'tail'
        assert model.model is None

    @pytest.mark.parametrize('limit', [None, 64000])
    def test_memory_cannot_override_the_history_budget(self, limit):
        with pytest.raises(ValidationError, match='Extra inputs are not permitted'):
            ChatNodeModel(max_input_tokens=limit, memory={'max_input_tokens': 32000})
