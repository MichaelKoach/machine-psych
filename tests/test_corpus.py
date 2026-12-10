"""Corpus loading and side tables.

Built on a real three-provider run, because the questions this module answers only
become questions when a corpus holds more than one provider — an empty citations
table is unambiguous with one provider and ambiguous with three.
"""

from __future__ import annotations

import contextlib
import io
import json
import pathlib

import pandas as pd
import pytest

import machine_psych.runner as R
from machine_psych.corpus import (
    capability_note,
    citations,
    load_corpus,
    queries,
    sources,
    units,
)
from machine_psych.corpus import sources as mp_sources

FIXTURES = pathlib.Path(__file__).parent / "fixtures"

SPEC = {
    "investigation_id": "c",
    "studies": [{
        "study_id": "s1",
        "probes": [{"probe_id": "triad", "prompt_paths": [["Which two?"]]}],
        "providers": {
            "anthropic/claude-sonnet-5": {"reasoning": "off", "search": True,
                                          "repetitions": 2},
            "openai/gpt-5.6-sol": {"reasoning": "high", "search": True,
                                   "repetitions": 2},
            "gemini/gemini-3.7-flash": {"reasoning": "medium", "max_tokens": 16384,
                                        "search": True, "repetitions": 2},
        },
    }],
}


def _response(name, provider):
    return json.loads((FIXTURES / provider / f"{name}.json").read_text())["response"]


def _fake(cfg):
    if cfg.get("generation_config"):
        return _response("grounded_ok", "gemini")
    if cfg.get("store") is False and "input" in cfg:
        return _response("grounded_ok", "openai")
    return _response("grounded_ok", "anthropic")


@pytest.fixture
def corpus(tmp_path):
    R.set_base(tmp_path)
    with contextlib.redirect_stdout(io.StringIO()):
        run = R.load_investigation(SPEC)
        R.run_investigation(run, dispatch=_fake, verbose=False, export=False)
        return load_corpus("c")


# ═══════════════════════════════════════════════════════════════════════════════
# Loading
# ═══════════════════════════════════════════════════════════════════════════════

def test_one_frame_holds_every_provider(corpus):
    assert len(corpus) == 6
    assert set(corpus.provider) == {"anthropic", "openai", "gemini"}


def test_structural_nulls_raise_rather_than_fill(corpus, tmp_path):
    """`turn` is written by the runner on every record.

    A null means the file is corrupt, not that the value is unknown — and
    defaulting it to 0 would silently make a turn-3 record look like turn 0.
    """
    run_dir = pathlib.Path(corpus.attrs["run_dir"])
    path = min(run_dir.glob("[0-9]*.json"))
    record = json.loads(path.read_text())
    record["turn"] = None
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="corrupt"):
        with contextlib.redirect_stdout(io.StringIO()):
            load_corpus("c")


def test_side_tables_are_rederived_from_the_raw_response(corpus):
    """Not read from whatever the runner wrote.

    If the two ever disagree, trusting the stored value propagates the stale one
    — and a parser improving after a corpus was collected is the normal case,
    not an edge one.
    """
    assert len(citations(corpus)) > 0
    assert set(citations(corpus).provider) == {"anthropic", "openai", "gemini"}


# ═══════════════════════════════════════════════════════════════════════════════
# The filtering bug
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("provider", ["anthropic", "openai", "gemini"])
def test_side_tables_follow_the_filter(corpus, provider):
    """Silent wrong data, and the kind that looks plausible.

    The cache is keyed by investigation/run and that key SURVIVES a filter, so an
    earlier version returned every provider's citations against a one-provider
    frame. Every row was real, the count was wrong, and nothing would have
    flagged it.
    """
    sub = corpus[corpus.provider == provider]
    cited = citations(sub)
    assert set(cited.provider) <= {provider}
    assert len(cited) < len(citations(corpus))


def test_an_empty_filter_yields_empty_side_tables(corpus):
    empty = corpus[corpus.provider == "nonexistent"]
    assert len(citations(empty)) == 0
    assert len(sources(empty)) == 0


def test_a_rebuilt_frame_raises_rather_than_guessing(corpus):
    """`attrs` does not survive `concat`, which is why the tables are not stored
    there in the first place. The error says to reload rather than returning
    something plausible."""
    rebuilt = pd.DataFrame(corpus.to_dict("records"))
    with pytest.raises(KeyError, match="Reload"):
        citations(rebuilt)


# ═══════════════════════════════════════════════════════════════════════════════
# Three mechanisms, one table
# ═══════════════════════════════════════════════════════════════════════════════

def test_all_three_citation_mechanisms_in_one_frame(corpus):
    cited = citations(corpus)
    assert set(cited.offset_unit) == {"quoted", "char", "byte"}


def test_quote_is_populated_regardless_of_mechanism(corpus):
    """Offsets are provenance; the quote is what an analysis compares.

    Extracted where only offsets exist, read where it is supplied — and a loader
    applying the wrong offset convention produces spans that are silently wrong
    and drift further into the answer.
    """
    assert citations(corpus)["quote"].notna().all()


def test_domain_is_a_real_domain_where_urls_are_ordinary(corpus):
    """The bug that survived a full live run and 314 passing tests.

    `is_redirect` was absent from two providers' `sources` rows, so
    `df.get(col, default)` returned a column of NaN — and **NaN is truthy**, so
    every row took the redirect branch and `domain` held page titles like
    "Purpose Built Qualitative Research Platform - Discuss.io" for a URL of
    https://www.discuss.io/platform/.

    It was caught by reading output, not by a test, and it would have corrupted
    every source-grouped analysis the scraping layer does.
    """
    src = mp_sources(corpus)
    for prov in ("anthropic", "openai"):
        rows = src[src.provider == prov]
        assert len(rows), prov
        assert not rows.domain.str.contains(" ").any(), (
            f"{prov} domains contain spaces — they are titles, not domains")
        assert rows.is_redirect.notna().all(), (
            f"{prov} sources omit is_redirect; NaN routes to the wrong branch")


def test_a_missing_is_redirect_raises_rather_than_defaulting(corpus):
    """A default that produces the WRONG BRANCH is worse than one that errors."""
    import pandas as pd_

    from machine_psych.corpus import _domains
    df = pd_.DataFrame([{"title": "t", "url": "https://x.com/a"}])
    with pytest.raises(KeyError, match="is_redirect"):
        _domains(df)


def test_domain_comes_from_title_where_urls_are_redirects(corpus):
    """One provider's URLs are redirects whose netloc is always the same host, so
    parsing them would give one meaningless value for every source."""
    cited = citations(corpus)
    gem = cited[cited.provider == "gemini"]
    assert len(gem)
    assert not gem.domain.str.contains("vertexaisearch").any()
    assert gem.domain.nunique() > 1


# ═══════════════════════════════════════════════════════════════════════════════
# Absence vs unavailability
# ═══════════════════════════════════════════════════════════════════════════════

def test_cited_and_retrieved_are_separate_booleans(corpus):
    """`retrieved` is None where a provider does not report what it saw.

    "Does not report" is a different claim from "saw nothing", and conflating
    them makes the quieter providers look more selective than the one that
    publishes its whole retrieval set.
    """
    srcs = sources(corpus)
    anth = srcs[srcs.provider == "anthropic"]
    others = srcs[srcs.provider != "anthropic"]
    assert anth.retrieved.notna().all()
    assert others.retrieved.isna().all()


def test_retrieved_only_excludes_unknown_not_just_false(corpus):
    """None must not match a `retrieved == True` filter."""
    only = sources(corpus, retrieved_only=True)
    assert set(only.provider) == {"anthropic"}


def test_capability_note_explains_an_empty_table(corpus):
    """The thing a caller needs to read an empty side table correctly.

    An empty citations frame for a provider means it cited nothing OR that it
    cannot cite — one is a finding about the model, the other about the API.
    """
    note = capability_note(corpus, "retrieval_set")
    assert note["anthropic/claude-sonnet-5"] is True
    assert note["openai/gpt-5.6-sol"] is False

    reasoning = capability_note(corpus, "readable_reasoning")
    assert reasoning["anthropic/claude-sonnet-5"] is False
    assert reasoning["gemini/gemini-3.7-flash"] is True


def test_grounded_is_populated_on_every_provider(corpus):
    """`grounded` used to be Gemini-only, on the belief that only Gemini treated
    the search tool as a permission rather than a condition.

    Measured 2026-09-09: **all three decline to search on a prompt that does not
    need it**, even with the tool attached. The belief came from testing one
    provider and generalising.

    So an arm labelled "grounded" contains ungrounded records on EVERY provider,
    and the column must be read per record everywhere.
    """
    assert corpus.grounded.notna().all(), (
        "some provider still returns None — `search_conditional` is True for all "
        "three, so every parser should populate this")


def test_tier3_columns_are_never_filled(corpus):
    """A fill is a claim.

    `fillna(0)` on a token sum says a failed record contributed nothing — true.
    `fillna(False)` on `grounded` says a provider declined to do something it
    cannot do — false, and it destroys the distinction the whole design turns on.
    """
    for col in ("n_sources_retrieved", "thought_text"):
        assert corpus[col].isna().any(), f"{col} has no nulls — was it filled?"


# ═══════════════════════════════════════════════════════════════════════════════
# Identity and grouping
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("table", [citations, sources, queries, units])
def test_side_tables_carry_identity(corpus, table):
    """So they group without a merge, which is the whole reason for duplicating
    these columns onto every row."""
    df = table(corpus)
    assert len(df)
    for col in ("record_id", "provider", "probe", "rep", "condition"):
        assert col in df.columns, f"{table.__name__} lacks {col}"


def test_grouping_works_without_a_merge(corpus):
    grouped = citations(corpus).groupby(["provider", "offset_unit"]).size()
    assert len(grouped) == 3


def test_record_id_filter(corpus):
    assert set(citations(corpus, record_id=0).record_id) <= {0}


def test_prompt_hash_joins_across_providers(corpus):
    """The mechanism the cross-provider design rests on.

    The same prompt sent to three providers produces three records that join on
    content, with no shared identifier and no coordination.
    """
    assert corpus.prompt_hash.nunique() == 1
    assert corpus.provider.nunique() == 3


def test_truncated_is_not_reported_as_a_failure(tmp_path, capsys):
    """A truncated record is a SUCCESS with a partial answer.

    On the first live run, four truncated records carrying 582–1,169 characters
    of usable text were summarised as `ok: 0`, which read as total failure for a
    study that had worked exactly as designed. The fifth state exists precisely
    because calling those failures discards a real answer.
    """
    R.set_base(tmp_path)

    def truncating(cfg):
        body = _response("grounded_ok", "anthropic")
        body = json.loads(json.dumps(body))
        body["stop_reason"] = "max_tokens"
        return body

    spec = json.loads(json.dumps(SPEC))
    spec["studies"][0]["providers"] = {
        "anthropic/claude-sonnet-5": {"reasoning": "off", "repetitions": 1}}
    with contextlib.redirect_stdout(io.StringIO()):
        run = R.load_investigation(spec)
        R.run_investigation(run, dispatch=truncating, verbose=False, export=False)
    load_corpus("c")
    out = capsys.readouterr().out
    assert "truncated" in out
    assert "failed" not in out, "a truncated record was counted as a failure"


def test_side_tables_ride_in_attrs_not_a_module_cache(corpus):
    """They lived in a module-level LRU cache, with only a KEY in `attrs`, on the
    stated grounds that "the tables themselves would be lost by the first
    filter".

    That is false, and the comment contradicted itself — the key and the tables
    live in the same dict, so either both survive or neither does. Measured:
    `attrs` carries DataFrames through every operation tried.

    Removing the cache removed an LRU eviction, a key indirection, and a
    "reload with load_corpus()" error path, all guarding a non-problem.
    """
    assert "side_tables" in corpus.attrs
    assert "key" not in corpus.attrs, "the key indirection is gone"

    for view in (corpus[corpus.provider == "anthropic"],
                 corpus.head(2), corpus.copy(), corpus.sort_values("record_id")):
        assert "side_tables" in view.attrs
        citations(view)      # does not raise


def test_a_hand_built_frame_says_so_rather_than_returning_wrong_rows(corpus):
    import pandas as pd_
    rebuilt = pd_.DataFrame(corpus.to_dict("records"))
    with pytest.raises(KeyError, match="built rather than loaded"):
        citations(rebuilt)


def test_load_errors_list_the_alternatives(corpus, tmp_path):
    """The standard the rest of the package holds itself to.

    `caps_for` names the known models; the analysis filters name the available
    columns. These three said only what was absent, and a typo'd investigation
    name is the commonest way to arrive here.
    """
    with pytest.raises(FileNotFoundError, match="Available"):
        load_corpus("no-such-investigation")

    with pytest.raises(FileNotFoundError, match="Available"):
        load_corpus(corpus.attrs["investigation"], run="1999-01-01_00-00-00")


def test_an_empty_side_table_keeps_its_columns(corpus):
    """A corpus where NOTHING grounded has no sources and no citations at all.

    A bare empty frame has no `record_id` to filter on, so `read()` raised
    AttributeError on any all-ungrounded corpus — a common shape rather than an
    edge case, and one the fixtures happened not to produce.
    """
    import pandas as pd

    empty = corpus.copy()
    empty.attrs = dict(corpus.attrs)
    empty.attrs["side_tables"] = {k: pd.DataFrame()
                                 for k in corpus.attrs["side_tables"]}

    for fn in (sources, citations, queries):
        table = fn(empty)
        assert len(table) == 0
        assert "record_id" in table.columns, (
            f"{fn.__name__} returned an empty frame with no columns — every "
            f"filter and groupby downstream of it raises")


# ═══════════════════════════════════════════════════════════════════════════════
# attrs must be comparable — found in a live 1,536-record run, 2026-09-26
# ═══════════════════════════════════════════════════════════════════════════════

def test_a_wide_corpus_can_be_displayed(corpus):
    """**It crashed on `display(corpus.head())`.** pandas rebuilds a frame too wide
    to show whole with `concat`, and concat compares `attrs` with `==`. DataFrames
    stored there made that comparison ambiguous, so the display raised."""
    import pandas as pd

    with pd.option_context("display.max_columns", 6):
        repr(corpus.head())
        corpus.head()._repr_html_()


def test_concat_of_one_corpus_keeps_its_side_tables(corpus):
    """The comment in `load_corpus` claimed side tables survived concat. It was
    measured on a case that never compared two frames each carrying tables — the
    case that fails."""
    import pandas as pd

    rejoined = pd.concat([corpus.iloc[:1], corpus.iloc[1:]])
    assert len(rejoined) == len(corpus)
    assert len(sources(rejoined)) == len(sources(corpus))


def test_concat_of_different_corpora_does_not_raise(corpus):
    """Different corpora compare unequal, so pandas drops the attrs rather than
    raising. The accessors then say plainly the frame must be reloaded."""
    import copy

    import pandas as pd

    other = corpus.copy()
    other.attrs = copy.deepcopy(corpus.attrs)
    other.attrs["side_tables"].token = "a-different-run"
    combined = pd.concat([corpus, other])
    assert len(combined) == 2 * len(corpus)


def test_side_table_token_survives_a_deep_copy(corpus):
    """pandas deep-copies attrs on most operations. Losing the token would make
    every slice stop comparing equal to the corpus it came from."""
    import copy

    before = corpus.attrs["side_tables"]
    after = copy.deepcopy(corpus.attrs)["side_tables"]
    assert after.token == before.token
    assert after == before


def test_every_parsed_column_is_rederived_not_only_the_side_tables(corpus, tmp_path):
    """Only the side tables were re-derived, so after a parser fix `n_citations`
    and `answer_text` kept their collection-time values and could contradict the
    citations table. Every parsed column now comes from the raw response, and the
    load reports which ones changed."""
    from machine_psych.corpus import load_corpus
    f = pathlib.Path(corpus.file.iloc[0])
    rec = json.loads(f.read_text())
    truth = {k: rec[k] for k in ("answer_text", "n_citations", "status")}
    rec.update(answer_text="stale", n_citations=999, status="error")
    f.write_text(json.dumps(rec))

    with contextlib.redirect_stdout(io.StringIO()):
        again = load_corpus(corpus.attrs["investigation"])
    row = again[again.file == str(f)].iloc[0]
    for key, value in truth.items():
        assert row[key] == value, key
    assert again.attrs["reparsed"] == {"answer_text": 1, "n_citations": 1,
                                       "status": 1}


def test_a_fresh_corpus_reparses_to_what_was_recorded(corpus):
    """The runner and the loader share one column mapping, so on a corpus
    collected by the current parser nothing should differ."""
    assert corpus.attrs["reparsed"] == {}
