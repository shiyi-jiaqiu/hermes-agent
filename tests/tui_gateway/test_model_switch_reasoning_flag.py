"""``config.set model "X --reasoning <level>"`` on the TUI gateway: the effort rides with the pick.

Applied AFTER the live swap (``agent.switch_model`` re-resolves ``reasoning_config`` from
config.yaml) and scoped like the pick: a session pin by default, ``agent.reasoning_effort`` on
``--global``. The Ink TUI picker and the classic CLI both emit this exact shape.
"""

from hermes_cli.runtime_settings import stored_settings
from tests.fixtures.storage_read import session_row
from types import SimpleNamespace

import pytest

from tui_gateway import server


class _Agent:
    def __init__(self):
        self.model, self.provider, self.base_url, self.api_key, self.api_mode = "old", "nous", "", "", ""
        self.reasoning_config = {"enabled": True, "effort": "medium"}

    def switch_model(self, **_kw):
        self.reasoning_config = {"enabled": True, "effort": "medium"}  # re-resolved from config


@pytest.fixture
def _quiet_switch(monkeypatch, tmp_path):
    result = SimpleNamespace(
        success=True, new_model="new/model", target_provider="nous", base_url="", api_key="key",
        api_mode="chat_completions", warning_message="", model_info=None, error_message="",
        runtime_capabilities=None, request_overrides=None)
    monkeypatch.setattr("hermes_cli.model_switch.switch_model", lambda **_kw: result)
    monkeypatch.setattr("hermes_cli.model_switch.persist_model_selection", lambda _r: None)
    monkeypatch.setattr("hermes_cli.model_cost_guard.expensive_model_warning", lambda *a, **k: None)
    for name in ("_restart_slash_worker", "_persist_live_session_runtime", "_persist_live_session_system_prompt",
                 "_append_model_switch_marker", "_emit_session_info"):
        monkeypatch.setattr(server, name, lambda *a, **k: None)
    written = {}
    monkeypatch.setattr(server, "_write_config_key", lambda k, v: written.__setitem__(k, v))
    from persistence_assembly import open_persistence, profile_scope
    db = open_persistence(profile_scope(home=tmp_path))
    monkeypatch.setattr(server, "_get_db", lambda: db)
    monkeypatch.setattr(server, "_emit", lambda *a, **k: None)
    monkeypatch.setattr(server, "_session_info", lambda *a, **k: {})
    yield written, db
    db.close()


def test_reasoning_flag_survives_the_swap_and_pins_the_session(_quiet_switch, monkeypatch):
    agent = _Agent()
    session = {"agent": agent}
    from tests.tui_gateway.settings_helpers import bind_settings_session
    written, db = _quiet_switch
    bind_settings_session(monkeypatch, server, "sid", session, db)

    out = server._apply_model_switch("sid", session, "new/model --provider nous --reasoning high --session")

    assert out["value"] == "new/model"
    assert agent.reasoning_config == {"enabled": True, "effort": "medium"}
    assert session["agent"] is None
    assert stored_settings(session_row(db, "sid"))["reasoning"] == "high"
    assert session["create_reasoning_override"] == {"enabled": True, "effort": "high"}
    assert "agent.reasoning_effort" not in written


def test_reasoning_flag_with_global_writes_config_and_drops_the_pin(_quiet_switch, monkeypatch):
    agent = _Agent()
    session = {"agent": agent, "create_reasoning_override": {"enabled": True, "effort": "low"}}
    from tests.tui_gateway.settings_helpers import bind_settings_session
    written, db = _quiet_switch
    bind_settings_session(monkeypatch, server, "sid", session, db)

    server._apply_model_switch("sid", session, "new/model --provider nous --reasoning none --global")

    assert session["agent"] is None
    assert written["agent.reasoning_effort"] == "none"
    assert session.get("create_reasoning_override") is None
    assert stored_settings(session_row(db, "sid"))["reasoning"] == "none"
    assert stored_settings(session_row(db, "sid"))["reasoning_inherited"] is True

    with pytest.raises(ValueError):
        server._apply_model_switch("sid", {"agent": _Agent()}, "new/model --reasoning turbo")
