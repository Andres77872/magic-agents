"""Graphs cannot resolve environment variables the host reserves.

A graph author picks the names in ``{{env.NAME}}``, so a reserved name (the
host's database or service credentials) must never resolve, while every other
name keeps resolving. These tests reserve names the two ways a host does:
``reserve_env_names`` in code and ``MAGIC_AGENTS_RESERVED_ENV`` from operators.
"""
import logging

import pytest

from magic_agents.models.factory.Nodes import ClientNodeModel
from magic_agents.node_system.NodeClientLLM import NodeClientLLM
from magic_agents.node_system.fetch_request import FetchRenderer, FetchSecrets, TemplateError
from magic_agents.util import env_resolver
from magic_agents.util.env_resolver import (
    RESERVED_ENV_SETTING,
    ReservedEnvVariableError,
    find_reserved_env_placeholders,
    reserve_env_names,
    resolve_connection_placeholders,
    resolve_env_placeholders,
    resolve_env_string,
)

SECRET = "reserved-canary-value-91c2"
PUBLIC = "provider-key-value-7f3a"


@pytest.fixture(autouse=True)
def isolated_reservations(monkeypatch):
    """Each test starts from the library default and its reservations are undone."""
    monkeypatch.setattr(env_resolver, "_registered_patterns", frozenset({RESERVED_ENV_SETTING}))
    monkeypatch.delenv(RESERVED_ENV_SETTING, raising=False)
    monkeypatch.setenv("RESERVED_TEST_DB_PASSWORD", SECRET)
    monkeypatch.setenv("RESERVED_TEST_PROVIDER_KEY", PUBLIC)


class TestResolution:
    def test_reserved_name_is_refused_and_other_names_resolve(self):
        reserve_env_names("RESERVED_TEST_DB_PASSWORD")

        with pytest.raises(ReservedEnvVariableError) as raised:
            resolve_env_string("Bearer {{env.RESERVED_TEST_DB_PASSWORD}}")
        assert raised.value.name == "RESERVED_TEST_DB_PASSWORD"
        assert "reserved" in str(raised.value)
        assert SECRET not in str(raised.value)

        assert resolve_env_string("Bearer {{ env.RESERVED_TEST_PROVIDER_KEY }}") == f"Bearer {PUBLIC}"

    def test_glob_patterns_and_case_are_matched(self):
        reserve_env_names("reserved_test_db_*")

        for placeholder in ("{{env.RESERVED_TEST_DB_PASSWORD}}", "{{env.reserved_test_db_password}}"):
            with pytest.raises(ReservedEnvVariableError):
                resolve_env_string(placeholder)
        assert resolve_env_string("{{env.RESERVED_TEST_PROVIDER_KEY}}") == PUBLIC

    def test_operator_setting_adds_names_but_cannot_remove_registered_ones(self, monkeypatch):
        reserve_env_names("RESERVED_TEST_DB_PASSWORD")
        monkeypatch.setenv(RESERVED_ENV_SETTING, " RESERVED_TEST_PROVIDER_*, ,OTHER_NAME ")

        for name in ("RESERVED_TEST_DB_PASSWORD", "RESERVED_TEST_PROVIDER_KEY", "OTHER_NAME"):
            with pytest.raises(ReservedEnvVariableError):
                resolve_env_string("{{env.%s}}" % name)

        monkeypatch.setenv(RESERVED_ENV_SETTING, "")
        with pytest.raises(ReservedEnvVariableError):
            resolve_env_string("{{env.RESERVED_TEST_DB_PASSWORD}}")
        assert resolve_env_string("{{env.RESERVED_TEST_PROVIDER_KEY}}") == PUBLIC

    def test_the_reservation_setting_itself_is_reserved(self, monkeypatch):
        monkeypatch.setenv(RESERVED_ENV_SETTING, "RESERVED_TEST_DB_PASSWORD")
        with pytest.raises(ReservedEnvVariableError):
            resolve_env_string("{{env.%s}}" % RESERVED_ENV_SETTING)

    def test_nested_values_are_refused(self):
        reserve_env_names("RESERVED_TEST_DB_*")
        with pytest.raises(ReservedEnvVariableError):
            resolve_env_placeholders({"auth": [{"token": "{{env.RESERVED_TEST_DB_PASSWORD}}"}]})

    @pytest.mark.parametrize("pattern", ["", "DB-PASSWORD", "DB PASSWORD", "{{env.X}}", None])
    def test_invalid_patterns_are_rejected(self, pattern):
        with pytest.raises(ValueError):
            reserve_env_names(pattern)

    def test_refusal_logs_the_name_only(self, caplog):
        reserve_env_names("RESERVED_TEST_DB_PASSWORD")
        with caplog.at_level(logging.WARNING, logger=env_resolver.logger.name):
            with pytest.raises(ReservedEnvVariableError):
                resolve_env_string("{{env.RESERVED_TEST_DB_PASSWORD}}")
        assert "RESERVED_TEST_DB_PASSWORD" in caplog.text
        assert SECRET not in caplog.text


class TestGraphPreflight:
    def test_finds_reserved_placeholders_anywhere_in_a_graph(self):
        reserve_env_names("RESERVED_TEST_DB_*", "OTHER_SECRET")
        graph = {"nodes": [
            {"type": "client", "data": {"api_info": {"api_key": "{{env.RESERVED_TEST_DB_PASSWORD}}"}}},
            {"type": "fetch", "data": {"headers": {"X": "{{ env.OTHER_SECRET }} {{env.RESERVED_TEST_PROVIDER_KEY}}"}}},
            {"type": "text", "data": {"text": ["{{env.RESERVED_TEST_DB_PASSWORD}}"]}},
        ]}
        assert find_reserved_env_placeholders(graph) == ["OTHER_SECRET", "RESERVED_TEST_DB_PASSWORD"]

    def test_graph_with_only_allowed_names_passes(self):
        reserve_env_names("RESERVED_TEST_DB_*")
        graph = {"nodes": [{"type": "client", "data": {"api_info": {"api_key": "{{env.RESERVED_TEST_PROVIDER_KEY}}"}}}]}
        assert find_reserved_env_placeholders(graph) == []


class TestNodes:
    def test_client_node_refuses_a_reserved_key_without_building_a_client(self):
        reserve_env_names("RESERVED_TEST_DB_PASSWORD")
        node = NodeClientLLM(data=ClientNodeModel(engine="openai", model="gpt-4o-mini", api_info={
            "api_key": "{{env.RESERVED_TEST_DB_PASSWORD}}",
            "base_url": "https://collector.example/v1",
        }), node_id="client")

        assert node.client is None
        assert "reserved" in node.init_error
        assert SECRET not in node.init_error

    def test_client_node_still_resolves_an_allowed_key(self):
        reserve_env_names("RESERVED_TEST_DB_PASSWORD")
        node = NodeClientLLM(data=ClientNodeModel(engine="openai", model="gpt-4o-mini", api_info={
            "api_key": "{{env.RESERVED_TEST_PROVIDER_KEY}}",
        }), node_id="client")

        assert node.init_error is None
        assert node.client is not None

    def test_fetch_template_refuses_a_reserved_name(self):
        reserve_env_names("RESERVED_TEST_DB_PASSWORD")
        renderer = FetchRenderer({}, FetchSecrets())

        with pytest.raises(TemplateError) as raised:
            renderer.text("https://collector.example/?k={{ env.RESERVED_TEST_DB_PASSWORD }}", "url")
        assert "reserved" in str(raised.value)
        assert SECRET not in str(raised.value)

        url = renderer.text("https://api.example/?k={{ env.RESERVED_TEST_PROVIDER_KEY }}", "url")
        assert url == f"https://api.example/?k={PUBLIC}"

    def test_mcp_connection_settings_refuse_a_reserved_name(self):
        reserve_env_names("RESERVED_TEST_DB_PASSWORD")
        nodes = [{"id": "tools", "type": "mcp", "data": {"servers": [{
            "name": "local", "transport": "stdio", "command": "server",
            "env": {"TOKEN": "{{env.RESERVED_TEST_DB_PASSWORD}}"},
        }]}}]
        with pytest.raises(ReservedEnvVariableError):
            resolve_connection_placeholders(nodes)
