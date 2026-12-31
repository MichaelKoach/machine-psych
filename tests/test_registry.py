"""Registering a model the capability table does not know yet."""

import contextlib
import io
import json
import pathlib

import pytest

import machine_psych as mp
import machine_psych.registry as reg
from machine_psych import capabilities, paths

NEW = "openai/gpt-6.2-sol"


def _fake_openai(provider, body):
    """An OpenAI that answers the qualification probes the way the real one does."""
    if body.get("reasoning", {}).get("effort") == "__drift_probe_invalid__":
        return 400, {"error": {"type": "invalid_request_error", "message":
                               "Invalid value. Supported values are: 'none', "
                               "'low', 'medium', 'high', and 'xhigh'."}}
    if any(isinstance(v, dict) and "__drift_probe_invalid__" in v.values()
           for v in body.values()) or "__drift_probe_invalid__" in body.values():
        return 400, {"error": {"message": "invalid value"}}
    if "temperature" in body:
        return 400, {"error": {"message": "Unsupported parameter: 'temperature'"}}
    if body.get("tools"):
        return 200, {"output": [{"type": "web_search_call"},
                                {"type": "message", "content": [
                                    {"text": "news", "annotations": [
                                        {"start_index": 0, "end_index": 4}]}]}]}
    return 200, {"output": [{"type": "message", "content": [{"text": "ok"}]}],
                 "usage": {"output_tokens_details": {"reasoning_tokens": 0}}}


@pytest.fixture
def base(tmp_path):
    before = paths.BASE
    paths.set_base(tmp_path)
    yield tmp_path
    paths.set_base(before)
    capabilities.CAPABILITIES.pop(NEW, None)


def _quiet(fn, *a, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **kw)


def test_registering_measures_what_it_can_and_labels_the_rest_borrowed(base):
    caps = _quiet(mp.ensure_registered, NEW, register=True, dispatch=_fake_openai)
    assert caps.reasoning_levels == ("none", "low", "medium", "high", "xhigh")
    assert caps.evidence["reasoning_levels"] == "single"
    assert caps.evidence["reasoning_off"] == "single"
    assert caps.sampling_meaningful is False
    # Not measurable from one call: borrowed, and labelled with its source.
    assert caps.evidence["cross_turn"].startswith("inherited:openai/")
    assert "cross_turn" in mp.provisional(NEW)


def test_a_registered_model_is_known_in_the_next_session(base):
    _quiet(mp.ensure_registered, NEW, register=True, dispatch=_fake_openai)
    saved = json.loads((base / "Models" / "model_registry.json").read_text())
    assert saved[NEW]["registration"]["inherited_from"].startswith("openai/")

    capabilities.CAPABILITIES.pop(NEW)            # a fresh kernel
    assert mp.caps_for(NEW).reasoning_levels == ("none", "low", "medium",
                                                 "high", "xhigh")


def test_load_investigation_asks_and_registers(base, monkeypatch):
    asked = []
    monkeypatch.setattr("builtins.input", lambda prompt: asked.append(prompt) or "y")
    real = reg.qualify
    monkeypatch.setattr(reg, "qualify",
                        lambda model, dispatch=None: real(model, _fake_openai))
    spec = {"investigation_id": "r", "studies": [{
        "study_id": "s", "probes": [{"probe_id": "q", "prompt_paths": [["hi"]]}],
        "providers": {NEW: {"reasoning": "low"}}}]}
    run = _quiet(mp.load_investigation, spec)
    assert set(run.model) == {NEW}
    assert len(asked) == 1 and "hasn't been registered" in asked[0]


def test_answering_no_leaves_the_model_unknown(base, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda prompt: "n")
    with pytest.raises(mp.UnknownModelError):
        _quiet(mp.ensure_registered, NEW, dispatch=_fake_openai)
    assert not reg.registry_file().exists()


def test_with_no_one_to_ask_it_says_how_to_proceed(base, monkeypatch):
    def no_terminal(prompt):
        raise EOFError
    monkeypatch.setattr("builtins.input", no_terminal)
    with pytest.raises(RuntimeError, match="register=True"):
        mp.ensure_registered(NEW, dispatch=_fake_openai)


def test_register_false_refuses_as_before(base):
    with pytest.raises(mp.UnknownModelError):
        mp.ensure_registered(NEW, register=False)


def test_a_model_the_api_does_not_answer_for_is_not_saved(base):
    """A typo in the model name fails every probe. Saving that would register a
    model that does not exist."""
    def not_found(provider, body):
        return 404, {"error": {"message": "model not found"}}
    with pytest.raises(RuntimeError, match="answered none"):
        _quiet(mp.ensure_registered, "openai/gpt-6.2-sool", register=True,
               dispatch=not_found)
    assert not reg.registry_file().exists()


def test_a_provider_without_an_adapter_is_not_registered(base):
    with pytest.raises(RuntimeError, match="no models for provider"):
        reg.qualify("nobody/some-model", dispatch=_fake_openai)


def test_the_closest_relative_is_the_longest_shared_name():
    assert reg._closest("openai/gpt-5.6-nova").startswith("openai/gpt-5.6-")
    assert reg._closest("gemini/gemini-3.8-pro") == "gemini/gemini-3.8-flash"


def test_the_run_records_the_capability_entries_it_used(base, monkeypatch):
    """An auto-registered entry lives outside the repo, so `_run.json` keeps a
    copy of what the harness believed about every model it ran."""
    import machine_psych.runner as R
    from tests.test_runner import SPEC, _ok_body
    run = _quiet(R.load_investigation, SPEC)
    _quiet(R.run_investigation, run, dispatch=lambda c: _ok_body(c, 1),
           verbose=False, export=False)
    meta = json.loads(next((base / "Output Log" / "t").iterdir())
                      .joinpath("_run.json").read_text())
    assert set(meta["capabilities"]) == set(run.model)


def test_one_registry_serves_every_project_under_the_research_folder(tmp_path):
    """A project with its own base must find the shared registry, not start one."""
    research = tmp_path / "Research"
    (research / "Models").mkdir(parents=True)
    project = research / "Projects" / "Some project"
    project.mkdir(parents=True)
    before = paths.BASE
    try:
        paths.set_base(project)
        assert reg.registry_file() == research / "Models" / "model_registry.json"
    finally:
        paths.set_base(before)


def test_the_environment_can_name_the_registry(tmp_path, monkeypatch):
    monkeypatch.setenv("MACHINE_PSYCH_REGISTRY", str(tmp_path / "r.json"))
    assert reg.registry_file() == tmp_path / "r.json"


def test_the_registry_is_never_written_into_the_code_checkout(monkeypatch):
    """With no `set_base`, the base is the checkout. The registry must still
    land outside the code."""
    monkeypatch.delenv("MACHINE_PSYCH_REGISTRY", raising=False)
    checkout = pathlib.Path(reg.__file__).resolve().parents[1]
    before = paths.BASE
    try:
        paths.set_base(checkout)
        assert checkout not in reg.registry_file().resolve().parents
    finally:
        paths.set_base(before)


def test_a_hosts_own_new_model_borrows_from_the_hosts_own_model():
    from machine_psych.registry import _closest
    assert _closest("perplexity/hydra-1-flash") == "perplexity/sonar"
    assert _closest("perplexity/openai/gpt-6.3-astra").startswith("perplexity/openai/")
    assert _closest("openai/gpt-6.3-astra").startswith("openai/")
