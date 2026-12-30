"""Perplexity (the Agent API), written from the documentation.

Held to what docs.perplexity.ai says the API sends, not to recorded responses.
The first real calls replace these shapes, and a test here that then disagrees
is the one to fix.
"""

import contextlib
import io
import json
import pathlib

import pytest

import machine_psych as mp
from machine_psych import capabilities, paths
from machine_psych.providers import get_provider
from machine_psych.providers.perplexity import APP_PRESET, api_model

SONAR = "perplexity/sonar"
GPT = "perplexity/openai/gpt-6.2-sol"
# For the registration tests: a model the table does not hold.
NEW = "perplexity/anthropic/claude-opus-5-6"
ANSWER = "Acme leads the category [1], ahead of Beta [web:2]."


def _response(model="perplexity/sonar"):
    return {
        "id": "resp_1", "object": "response", "model": model,
        "status": "completed",
        "output": [
            {"type": "search_results", "queries": ["best crm"], "results": [
                {"id": 1, "url": "https://a.example/r", "title": "A",
                 "snippet": "...", "date": "2026-11-01", "source": "web"},
                {"id": 2, "url": "https://b.example/r", "title": "B"},
                {"id": 3, "url": "https://c.example/r", "title": "C"}]},
            {"type": "message", "id": "msg_1", "role": "assistant",
             "status": "completed",
             "content": [{"type": "output_text", "text": ANSWER}]},
        ],
        "usage": {"input_tokens": 1200, "output_tokens": 150,
                  "tool_calls_details": {"search_web": {"invocation": 1}}},
    }


def _fake_api(provider, body):
    if body.get("model") == "sonar":
        return 400, {"error": {"message": "Invalid model 'sonar'",
                               "type": "invalid_request_error"}}
    if (body.get("reasoning") or {}).get("effort"):
        return 400, {"error": {"message": "reasoning is not supported for this model",
                               "type": "invalid_request_error"}}
    if "temperature" in body:
        return 200, _response()
    if body.get("tools"):
        return 200, _response()
    return 200, {"model": "perplexity/sonar", "status": "completed",
                 "output": [{"type": "message", "content": [
                     {"type": "output_text", "text": "ok"}]}],
                 "usage": {"input_tokens": 5, "output_tokens": 30}}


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


def test_model_names_map_to_what_the_api_wants():
    assert api_model(SONAR) == "perplexity/sonar"
    assert api_model(GPT) == "openai/gpt-6.2-sol"


def test_the_request_goes_to_the_agent_api_with_search_as_a_tool():
    p = get_provider("perplexity", api_key="k")
    body = p.build("best crm?", {"model": SONAR, "search": True})
    assert p.url_for(body) == "https://api.perplexity.ai/v1/agent"
    assert body["model"] == "perplexity/sonar"
    assert body["tools"] == [{"type": "web_search"}]
    assert "store" not in body


def test_parse_reads_markers_as_citations_and_every_result_as_retrieved():
    parsed = get_provider("perplexity").parse(_response())
    assert parsed.answer_text == ANSWER
    assert [c["quote"] for c in parsed.citations] == ["[1]", "[web:2]"]
    first = parsed.citations[0]
    assert ANSWER[first["start"]:first["end"]] == "[1]"
    assert [c["url"] for c in parsed.citations] == ["https://a.example/r",
                                                    "https://b.example/r"]
    assert parsed.n_sources_retrieved == 3
    assert [s["cited"] for s in parsed.sources] == [True, True, False]
    assert parsed.n_queries == 1
    assert parsed.queries[0]["search"] == "best crm"
    assert parsed.grounded is True


def test_an_answer_without_search_is_ungrounded():
    body = _response()
    body["output"] = [body["output"][1]]
    parsed = get_provider("perplexity").parse(body)
    assert parsed.grounded is False
    assert parsed.n_sources_retrieved is None


def test_a_new_maker_model_registers_from_its_closest_perplexity_relative(base):
    caps = _quiet(mp.ensure_registered, NEW, register=True, dispatch=_fake_api)
    assert caps.reasoning_off is False
    assert caps.evidence["reasoning_off"] == "single"
    assert caps.evidence["retrieval_set"].startswith("inherited:perplexity/")


def test_a_registered_sonar_runs_end_to_end_and_files_have_no_folders(base):
    import machine_psych.runner as R
    spec = {"investigation_id": "pplx", "studies": [{
        "study_id": "s", "probes": [{"probe_id": "q", "prompt_paths": [["best crm?"]]}],
        "providers": {GPT: {"search": True}}}]}
    run = _quiet(R.load_investigation, spec, register=False)
    _quiet(R.run_investigation, run,
           dispatch=lambda cfg: _response("openai/gpt-6.2-sol"),
           verbose=False, export=False)
    run_dir = next((base / "Output Log" / "pplx").iterdir())
    names = [f.name for f in run_dir.glob("[0-9]*.json")]
    assert len(names) == 1 and "openai_gpt-6.2-sol" in names[0]
    corpus = _quiet(mp.load_corpus, "pplx")
    assert corpus.status.tolist() == ["ok"]
    assert corpus.attrs["reparsed"] == {}
    assert json.loads((run_dir / names[0]).read_text())["n_citations"] == 2


def test_the_app_arm_runs_unregistered_and_sends_the_pinned_preset(base):
    """The free app's stand-in is in the table, so it needs no registration,
    and the preset reaches the request as written."""
    import machine_psych.runner as R
    luna = "perplexity/openai/gpt-6-luna"
    spec = {"investigation_id": "app", "studies": [{
        "study_id": "s", "probes": [{"probe_id": "q", "prompt_paths": [["best crm?"]]}],
        "providers": {luna: {"search": True, "max_tokens": 8192,
                             "perplexity": {"app": APP_PRESET}}}}]}
    run = _quiet(R.load_investigation, spec, register=False)
    sent = []

    def dispatch(cfg):
        sent.append(cfg)
        return _response("openai/gpt-6-luna")

    _quiet(R.run_investigation, run, dispatch=dispatch, verbose=False, export=False)
    body = json.dumps(sent[0], default=str)
    assert '"effort": "fast@2026-11-11.0"' in body
    assert '"openai/gpt-6-luna"' in body and "web_search" in body


# ── recorded responses (2026-12-30) ──────────────────────────────────────────

FIX = pathlib.Path(__file__).parent / "fixtures" / "perplexity"


def _fixture(name):
    return json.loads((FIX / f"{name}.json").read_text(encoding="utf-8"))["response"]


def test_recorded_sonar_searches_and_cites_nothing():
    """Raw Sonar with web_search and no instructions: 15 pages retrieved, and an
    answer with no markers and no links. The app cites every claim."""
    body = _fixture("sonar_grounded")
    p = get_provider("perplexity")
    assert p.status(body) == ("ok", None)
    parsed = p.parse(body)
    assert parsed.grounded is True
    assert parsed.n_sources_retrieved == 15
    assert parsed.citations == []
    assert parsed.n_queries == 1
    assert len(parsed.queries) == 3          # one search, three query strings


def test_recorded_gpt_on_perplexity_cites_with_links():
    parsed = get_provider("perplexity").parse(_fixture("gpt_grounded"))
    assert parsed.n_sources_retrieved == 30
    answer = parsed.answer_text
    for c in parsed.citations:
        assert answer[c["start"]:c["end"]].startswith("[" + c["quote"] + "](")
    kinds = [c["type"] for c in parsed.citations]
    # Four links name a retrieved page (one only after ignoring case), and one
    # names a page the search never returned.
    assert kinds.count("link") == 4 and kinds.count("link_not_retrieved") == 1
    cited = {s["url"] for s in parsed.sources if s["cited"]}
    assert "https://www.hubspot.com/PRICING/sales" in cited
    assert "https://www.pipedrive.com/en/pricing" not in cited


@pytest.mark.parametrize("name", ["sonar_ungrounded", "gpt_ungrounded"])
def test_recorded_ungrounded_answers(name):
    parsed = get_provider("perplexity").parse(_fixture(name))
    assert parsed.grounded is False
    assert parsed.answer_text
