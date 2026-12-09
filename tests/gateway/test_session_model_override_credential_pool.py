"""Session /model overrides must attach credential_pool for 402 rotation."""

from __future__ import annotations

from unittest.mock import MagicMock, call

from gateway.run import GatewayRunner, _credential_pool_for_provider


def test_credential_pool_resolves_the_selected_endpoint_and_model(monkeypatch):
    pool = object()
    resolve = MagicMock(return_value={"credential_pool": pool, "base_url": "https://cpa.test/v1"})
    monkeypatch.setattr("hermes_cli.runtime_provider.resolve_runtime_provider", resolve)

    assert _credential_pool_for_provider(
        "custom:cpa", base_url="https://cpa.test/v1", target_model="gemini",
    ) is pool
    resolve.assert_called_once_with(
        requested="custom:cpa", explicit_base_url=None, target_model="gemini",
    )


def test_fast_session_override_includes_credential_pool(monkeypatch):
    runner = object.__new__(GatewayRunner)
    runner._session_model_overrides = {
        "sess-1": {
            "model": "kimi-k2.7",
            "provider": "custom:hyper",
            "api_key": "sk-test",
            "base_url": "https://hyper.charm.land/v1",
            "api_mode": "chat_completions",
        },
    }
    fake_pool = object()

    monkeypatch.setattr(
        "gateway.run._resolve_gateway_model",
        lambda _uc=None: "default-model",
    )
    resolve_pool = MagicMock(return_value=fake_pool)
    monkeypatch.setattr("gateway.run._credential_pool_for_provider", resolve_pool)

    model, runtime = runner._resolve_session_agent_runtime(session_key="sess-1")

    assert model == "kimi-k2.7"
    assert runtime.get("credential_pool") is fake_pool
    resolve_pool.assert_called_once_with("custom:hyper", "kimi-k2.7", "https://hyper.charm.land/v1")




def test_restored_route_resolves_its_own_credentials(monkeypatch):
    runner = object.__new__(GatewayRunner)
    runner._session_model_overrides = {"session": {
        "model": "gemini", "provider": "custom:cpa", "base_url": "https://cpa.test/v1", "api_mode": "codex_responses"}}
    resolve = MagicMock(return_value={"provider": "custom:cpa", "api_key": "cpa-key", "base_url": "https://cpa.test/v1"})
    monkeypatch.setattr("gateway.run._resolve_runtime_agent_kwargs_for_provider", resolve)
    monkeypatch.setattr("gateway.run._resolve_runtime_agent_kwargs", lambda: (_ for _ in ()).throw(AssertionError("ambient credentials used")))
    model, runtime = runner._resolve_session_agent_runtime(session_key="session")
    assert model == "gemini" and runtime["api_key"] == "cpa-key"
    assert runtime["api_mode"] == "codex_responses"
    # A named provider resolves its own endpoint; credentials must not come from another provider.
    assert resolve.call_args_list
    assert all(item == call("custom:cpa", target_model="gemini") for item in resolve.call_args_list)


def test_reattached_pool_is_selected_for_the_session_model_not_the_default(monkeypatch):
    """#132232: the pool a /model session re-attaches is resolved for the session's model; resolved for
    config's default, accounts benched only for the default vanish from the session's rotation."""
    seen: list = []

    def resolver(provider, target_model=None):
        seen.append((provider, target_model))
        return {"credential_pool": f"pool-for-{target_model}"}

    monkeypatch.setattr("gateway.run._resolve_runtime_agent_kwargs_for_provider", resolver)
    monkeypatch.setattr("gateway.run._resolve_gateway_model", lambda _uc=None: "benched-default")
    runner = object.__new__(GatewayRunner)
    runner._session_model_overrides = {"sess-1": {
        "model": "allowed-override", "provider": "openai-codex", "api_key": "sk-session",
        "base_url": "https://chatgpt.com/backend-api/codex", "api_mode": "codex_responses"}}

    _, runtime = runner._resolve_session_agent_runtime(session_key="sess-1")
    _, cached = runner._apply_session_model_override("sess-1", "benched-default", {})

    assert runtime["credential_pool"] == cached["credential_pool"] == "pool-for-allowed-override"
    assert seen and set(seen) == {("openai-codex", "allowed-override")}
