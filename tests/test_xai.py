"""xAI (Grok), written from the documentation.

These tests hold the adapter to what docs.x.ai says the API sends. They are NOT
recorded responses: the first real calls (registration, then
`drift/collect_fixtures.py`) replace these shapes with what the API actually
returns, and any test here that then disagrees is the one to fix.
"""

import contextlib
import io

import pytest

import machine_psych as mp
from machine_psych import capabilities, paths
from machine_psych.providers import get_provider

MODEL = "xai/grok-4.7"
URL = "https://example.com/report"
ANSWER = "Acme leads the category [[1]](https://example.com/report)."


def _response(**extra):
    """A grounded grok-4.7 response in the documented Responses API shape."""
    start = ANSWER.index("[[1]]")
    body = {
        "id": "resp_1", "model": "grok-4.7", "status": "completed",
        "output": [
            {"type": "reasoning", "id": "rs_1", "summary": [],
             "encrypted_content": "opaque"},
            {"type": "web_search_call", "id": "ws_1", "status": "completed",
             "action": {"type": "search", "query": "best crm",
                        "sources": [{"url": URL},
                                    {"url": "https://example.com/other"}]}},
            {"type": "custom_tool_call", "id": "xs_1", "name": "x_keyword_search",
             "input": "{\"query\": \"best crm\"}"},
            {"type": "message", "id": "msg_1", "role": "assistant", "content": [
                {"type": "output_text", "text": ANSWER, "annotations": [
                    {"type": "url_citation", "url": URL, "title": "1",
                     "start_index": start, "end_index": len(ANSWER) - 1}]}]},
        ],
        "usage": {"input_tokens": 900, "output_tokens": 300,
                  "output_tokens_details": {"reasoning_tokens": 120},
                  "server_side_tool_usage_details": {"web_search_calls": 1,
                                                     "x_search_calls": 1}},
    }
    body.update(extra)
    return body


def _fake_api(provider, body):
    """How the documentation says grok-4.7 answers the qualification probes."""
    effort = (body.get("reasoning") or {}).get("effort")
    if effort == "none":
        return 400, {"code": "Client specified an invalid argument",
                     "error": "Reasoning effort 'none' is not supported for grok-4.7"}
    if effort == "__drift_probe_invalid__":
        return 400, {"code": "Client specified an invalid argument",
                     "error": "Supported values are: 'low', 'medium', 'high', 'xhigh'"}
    if "temperature" in body:
        return 400, {"error": "Argument not supported on this model: temperature"}
    if body.get("tools"):
        return 200, _response()
    return 200, {"model": "grok-4.7", "status": "completed",
                 "output": [{"type": "message", "content": [
                     {"type": "output_text", "text": "ok"}]}],
                 "usage": {"input_tokens": 5, "output_tokens": 50,
                           "output_tokens_details": {"reasoning_tokens": 40}}}


@pytest.fixture
def base(tmp_path):
    before = paths.BASE
    paths.set_base(tmp_path)
    yield tmp_path
    paths.set_base(before)
    capabilities.CAPABILITIES.pop(MODEL, None)


def _quiet(fn, *a, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **kw)


# ── request ──────────────────────────────────────────────────────────────────

def test_search_is_the_apps_two_tools_by_default():
    body = get_provider("xai").build("q", {"model": MODEL, "search": True})
    assert [t["type"] for t in body["tools"]] == ["web_search", "x_search"]
    assert body["include"] == ["web_search_call.action.sources"]


def test_search_can_be_web_only_for_a_like_for_like_comparison():
    body = get_provider("xai").build(
        "q", {"model": MODEL,
              "search": {"x_search": False, "filters": {"excluded_domains": ["x.com"]}}})
    assert body["tools"] == [{"type": "web_search",
                              "filters": {"excluded_domains": ["x.com"]}}]


def test_the_request_goes_to_xai():
    provider = get_provider("xai", api_key="k")
    assert provider.url_for({}) == "https://api.x.ai/v1/responses"
    assert provider.headers()["Authorization"] == "Bearer k"


def test_the_key_is_read_from_the_conventional_environment_name(monkeypatch):
    monkeypatch.setenv("XAI_API_KEY", "from-env")
    monkeypatch.delitem(paths._API_KEYS, "xai", raising=False)
    assert paths.api_key("xai") == "from-env"


# ── status ───────────────────────────────────────────────────────────────────

def test_a_string_error_is_read_not_crashed_on():
    xai = get_provider("xai")
    assert xai.status({"code": "Client specified an invalid argument",
                       "error": "bad model"})[0] == "error"
    assert xai.status({"error": "Rate limit exceeded"})[0] == "unavailable"


def test_a_completed_answer_is_ok():
    assert get_provider("xai").status(_response()) == ("ok", None)


# ── parse ────────────────────────────────────────────────────────────────────

def test_parse_reads_the_answer_citations_and_both_searches():
    parsed = get_provider("xai").parse(_response())
    assert parsed.answer_text == ANSWER
    assert parsed.grounded is True
    assert parsed.citations[0]["quote"] == "[[1]](https://example.com/report)"
    assert parsed.citations[0]["offset_unit"] == "char"
    assert parsed.thinking_tok == 120
    assert parsed.thought_text is None          # encrypted only
    assert parsed.extra["n_x_search_calls"] == 1
    assert {q["caller"] for q in parsed.queries} == {"direct",
                                                     "x_search:x_keyword_search"}


def test_the_retrieval_set_waits_for_a_measurement():
    """`action.sources` is documented, not yet seen. Until the table says the
    model reports it, the side table makes no claim and the count is in `extra`."""
    parsed = get_provider("xai").parse(_response())
    assert parsed.n_sources_retrieved is None
    assert [s["url"] for s in parsed.sources] == [URL]
    assert parsed.extra["n_action_sources"] == 2


# ── registration ─────────────────────────────────────────────────────────────

def test_the_first_grok_model_registers_from_the_documented_entry(base):
    caps = _quiet(mp.ensure_registered, MODEL, register=True, dispatch=_fake_api)
    assert caps.reasoning_off is False
    assert caps.evidence["reasoning_off"] == "single"
    assert caps.sampling_meaningful is False
    assert caps.evidence["cross_turn"] == "inherited:xai-documented"
    assert "cross_turn" in mp.provisional(MODEL)


def test_a_registered_grok_runs_end_to_end(base):
    import machine_psych.runner as R
    _quiet(mp.ensure_registered, MODEL, register=True, dispatch=_fake_api)
    spec = {"investigation_id": "grok", "studies": [{
        "study_id": "s", "probes": [{"probe_id": "q", "prompt_paths": [["best crm?"]]}],
        "providers": {MODEL: {"reasoning": "low", "search": True}}}]}
    run = _quiet(R.load_investigation, spec, register=False)
    _quiet(R.run_investigation, run, dispatch=lambda cfg: _response(),
           verbose=False, export=False)
    corpus = _quiet(mp.load_corpus, "grok")
    assert corpus.status.tolist() == ["ok"]
    assert corpus.answer_text.iloc[0] == ANSWER
    assert corpus.attrs["reparsed"] == {}


def test_reasoning_off_is_refused_before_any_call(base):
    """grok-4.7 has no off arm; the spec is refused at load, not at the API."""
    import machine_psych.runner as R
    _quiet(mp.ensure_registered, MODEL, register=True, dispatch=_fake_api)
    spec = {"investigation_id": "grok", "studies": [{
        "study_id": "s", "probes": [{"probe_id": "q", "prompt_paths": [["hi"]]}],
        "providers": {MODEL: {"reasoning": "off"}}}]}
    with pytest.raises(Exception, match="reasoning"):
        _quiet(R.load_investigation, spec, register=False)

