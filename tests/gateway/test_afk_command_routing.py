"""Gateway routing contract for the machine-global AFK command."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agent import afk
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import MessageEvent
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from hermes_cli.commands import GATEWAY_KNOWN_COMMANDS, resolve_command


@pytest.fixture
def hermes_root(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "hermes_constants.get_default_hermes_root", lambda: tmp_path
    )
    return tmp_path


def _source(user_id: str = "U_ADMIN") -> SessionSource:
    return SessionSource(
        platform=Platform.SLACK,
        user_id=user_id,
        chat_id="D123",
        chat_type="dm",
    )


def _runner(*, admin_ids=()):
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(
        platforms={
            Platform.SLACK: PlatformConfig(
                enabled=True,
                token="***",
                extra={"allow_admin_from": list(admin_ids)},
            )
        }
    )
    runner.adapters = {Platform.SLACK: SimpleNamespace(typed_command_prefix="!")}
    return runner


def test_afk_is_registered_for_busy_gateway_dispatch():
    command = resolve_command("afk")

    assert command is not None
    assert command.name == "afk"
    assert command.busy_policy == "dispatch"
    assert command.admin_only is True
    assert "afk" in GATEWAY_KNOWN_COMMANDS


def test_afk_requires_an_explicit_gateway_admin():
    source = _source()

    denial = _runner()._check_slash_access(source, "afk")
    assert denial is not None
    assert "explicitly configured" in denial
    assert _runner(admin_ids=("U_ADMIN",))._check_slash_access(source, "afk") is None


@pytest.mark.asyncio
async def test_gateway_handler_normalizes_case_and_whitespace(hermes_root):
    runner = _runner(admin_ids=("U_ADMIN",))
    event = MessageEvent(text="/AFK   ON   lunch  ", source=_source())

    reply = await runner._handle_afk_command(event)

    committed = afk.read_status()
    assert committed.is_afk is True
    assert committed.message == "lunch"
    assert committed.transitioned_at is not None
    assert "AFK recorded" in reply
    assert committed.transitioned_at in reply
    assert committed.message in reply
    assert "!afk" in reply
    assert "/afk" not in reply


@pytest.mark.asyncio
async def test_bare_gateway_command_marks_afk(hermes_root):
    reply = await _runner(admin_ids=("U_ADMIN",))._handle_afk_command(
        MessageEvent(text="/afk", source=_source())
    )

    committed = afk.read_status()
    assert committed.is_afk is True
    assert committed.transitioned_at is not None
    assert committed.transitioned_at in reply
    assert "AFK recorded" in reply


@pytest.mark.asyncio
async def test_gateway_status_is_read_only(hermes_root):
    committed = afk.mark_afk("school run")
    runner = _runner(admin_ids=("U_ADMIN",))

    reply = await runner._handle_afk_command(
        MessageEvent(text="/afk status", source=_source())
    )

    assert afk.read_status() == committed
    assert "AFK" in reply


@pytest.mark.asyncio
async def test_new_gateway_component_reads_persisted_status(hermes_root):
    committed = afk.mark_afk("restart-safe")
    assert committed.transitioned_at is not None

    fresh_runner = _runner(admin_ids=("U_ADMIN",))
    reply = await fresh_runner._handle_afk_command(
        MessageEvent(text="/afk status", source=_source())
    )

    assert committed.transitioned_at in reply
    assert "restart-safe" in reply


@pytest.mark.asyncio
@pytest.mark.parametrize("verb", ["off", "back", "return"])
async def test_gateway_return_aliases_clear_afk(hermes_root, verb):
    afk.mark_afk()
    runner = _runner(admin_ids=("U_ADMIN",))

    reply = await runner._handle_afk_command(
        MessageEvent(text=f"/afk {verb}", source=_source())
    )

    assert afk.read_status().is_afk is False
    assert "AFK cleared" in reply


@pytest.mark.asyncio
async def test_afk_dispatches_while_an_agent_is_busy(hermes_root):
    runner = _runner(admin_ids=("U_ADMIN",))
    command = resolve_command("afk")

    reply = await runner._dispatch_busy_slash_command(
        MessageEvent(text="/afk on stepping out", source=_source()),
        command,
        "session-key",
        _source(),
    )

    assert afk.read_status().is_afk is True
    assert afk.read_status().message == "stepping out"
    assert "can't run" not in reply.lower()


def test_slack_bang_rewrite_is_exact_and_does_not_capture_chatter():
    slack_bolt = MagicMock()
    slack_bolt.async_app.AsyncApp = MagicMock
    slack_bolt.adapter.socket_mode.async_handler.AsyncSocketModeHandler = MagicMock
    slack_sdk = MagicMock()
    slack_sdk.web.async_client.AsyncWebClient = MagicMock
    for name, module in (
        ("aiohttp", MagicMock()),
        ("slack_bolt", slack_bolt),
        ("slack_bolt.async_app", slack_bolt.async_app),
        ("slack_bolt.adapter", slack_bolt.adapter),
        ("slack_bolt.adapter.socket_mode", slack_bolt.adapter.socket_mode),
        (
            "slack_bolt.adapter.socket_mode.async_handler",
            slack_bolt.adapter.socket_mode.async_handler,
        ),
        ("slack_sdk", slack_sdk),
        ("slack_sdk.web", slack_sdk.web),
        ("slack_sdk.web.async_client", slack_sdk.web.async_client),
    ):
        sys.modules.setdefault(name, module)

    from plugins.platforms.slack.adapter import _rewrite_known_bang_command

    assert _rewrite_known_bang_command("!afk") == "/afk"
    assert _rewrite_known_bang_command("!AFK   status ") == "/AFK   status "
    assert _rewrite_known_bang_command("!afk return") == "/afk return"
    assert _rewrite_known_bang_command("!afkeyboard") == "!afkeyboard"
    assert _rewrite_known_bang_command("going afk") == "going afk"


@pytest.mark.asyncio
async def test_persistence_failure_never_claims_the_old_or_new_state(monkeypatch):
    runner = _runner(admin_ids=("U_ADMIN",))
    monkeypatch.setattr(
        afk,
        "engage",
        lambda reason=None: (_ for _ in ()).throw(afk.AfkStateError("readback")),
    )

    reply = await runner._handle_afk_command(
        MessageEvent(text="/afk on lunch", source=_source())
    )

    lowered = reply.lower()
    assert "couldn't record" in lowered
    assert "unknown" in lowered
    assert "nothing changed" not in lowered
    assert "still marked" not in lowered


@pytest.mark.asyncio
async def test_clear_failure_reports_unknown_state(monkeypatch):
    runner = _runner(admin_ids=("U_ADMIN",))
    monkeypatch.setattr(
        afk,
        "clear",
        lambda: (_ for _ in ()).throw(afk.AfkStateError("readback")),
    )

    reply = await runner._handle_afk_command(
        MessageEvent(text="/afk off", source=_source())
    )

    lowered = reply.lower()
    assert "couldn't clear" in lowered
    assert "unknown" in lowered
    assert "cleared" not in lowered
    assert "weren't marked" not in lowered


@pytest.mark.asyncio
async def test_status_read_failure_reports_unknown_state(monkeypatch):
    runner = _runner(admin_ids=("U_ADMIN",))
    monkeypatch.setattr(
        afk,
        "get_state",
        lambda: (_ for _ in ()).throw(afk.AfkStateError("unreadable")),
    )

    reply = await runner._handle_afk_command(
        MessageEvent(text="/afk status", source=_source())
    )

    lowered = reply.lower()
    assert "couldn't read" in lowered
    assert "unknown" in lowered
    assert "marked available" not in lowered
