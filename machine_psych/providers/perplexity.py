"""Perplexity (the Agent API).

Perplexity is a search system that runs several models, so a model here is
named twice over: `perplexity/sonar` is Perplexity's own model;
`perplexity/openai/gpt-6.2-sol` is OpenAI's model answering from Perplexity's
search. The second is what separates the search system from the model: the
same model, two search stacks.

**To stand in for the free app, use `APP_PRESET`** on
`perplexity/openai/gpt-6-luna`. Measured 2026-12-30 against the app
(the project's Perplexity app-parity note): Perplexity's published `fast` preset shared
~71% of the app's searched sources; bare Sonar shared ~8% and cited nothing.
The preset is pinned to a version so a Perplexity update cannot change the arm
partway through a study. Re-check it against the app before a new study.

The Agent API (`POST /v1/agent`) follows OpenAI's Responses format, so this is
built on the OpenAI adapter. What differs:

Written from the documentation and checked against the first recorded
responses (2026-12-30, `tests/fixtures/perplexity`).

**Sources come in their own output items.** Each search the model runs adds a
`search_results` item listing every page it returned (`id`, `url`, `title`,
`snippet`, `date`, `last_updated`), all in one id space. That is a full
retrieval set, which OpenAI does not report.

**Citations are in the text**, as `[3]` or `[web:3]` markers pointing at a
result's `id`, or as markdown links to a result's URL (GPT 6.2 Sol, measured).
There are no annotations, so this module finds both and records their character
offsets itself. Sonar with no instructions cited nothing at all (measured).

**Search must be asked for.** Sonar answers from search only when the
`web_search` tool is in the request, and nothing can make the model use it.

**No `store`.** The Agent API is not documented as accepting it, and an
unknown field risks rejecting every call.
"""

from __future__ import annotations

import dataclasses
import re

from ..capabilities import CAPABILITIES, ModelCaps, UnknownModelError, model_of
from .openai import OpenAI

__all__ = ["APP_PRESET", "Perplexity"]

API_URL = "https://api.perplexity.ai/v1/agent"

SEARCH_TOOL = {"type": "web_search"}

# The free app's stand-in, as raw request fields for a spec's `perplexity` key:
#   "perplexity/openai/gpt-6-luna": {"search": True, "max_tokens": 8192,
#                                    "perplexity": {"app": APP_PRESET}}
# `effort` sent with `model` keeps the preset's search settings and
# instructions; the version pin keeps them fixed. Every parity-test response
# reported this version back.
APP_PRESET = {"effort": "fast@2026-11-11.0"}

# `[3]` from the fast preset, `[web:3]` from others; both name a result id.
MARKER = re.compile(r"\[(?:web:)?(\d+)\]")
# A markdown link. MEASURED 2026-12-30: GPT 6.2 Sol on Perplexity's search
# cited this way — `[Pipedrive](https://www.pipedrive.com/en/pricing)` — with
# no [n] markers at all.
LINK = re.compile(r"\[([^\]\n]{1,200})\]\((https?://[^)\s]+)\)")

# What the documentation says about perplexity/sonar, as the entry the first
# registration starts from (see `registry.qualify`). Not a model in the table:
# every field is labelled `inherited:perplexity-documented` until a probe
# measures it.
DOCUMENTED = ModelCaps(
    reasoning_off=False,
    reasoning_levels=(),
    readable_reasoning=False,
    verbosity=False,
    combined_token_budget=False,
    search=True,
    search_conditional=True,
    domain_filter="param",
    max_tool_calls=False,
    page_age=False,
    retrieval_set=True,
    citation_offsets="char",
    answer_extraction="structural",
    cross_turn="question_dependent",
    sampling_meaningful=False,
    sampling_silently_ignored=False,
    in_tok_processed_field="input_tokens",
    thinking_in_output_tokens=True,
    tokens_per_query=11100,
    evidence={},
    measured_on="documented",
    notes=("From docs.perplexity.ai, December 2026: model perplexity/sonar "
           "searches only with the web_search tool; search_results output items "
           "list every page returned; answers cite them with [n] or [web:n] "
           "markers. reasoning_levels empty because no reasoning control is "
           "documented for Sonar. tokens_per_query is OpenAI's figure, a "
           "placeholder for the cost estimate only."),
)


def _same_page(url: str | None) -> str | None:
    """A URL reduced to what decides whether two links name the same page.

    Case, a trailing slash and a fragment do not. MEASURED 2026-12-30: the
    answer linked `hubspot.com/pricing/sales` to the result
    `hubspot.com/PRICING/sales`.
    """
    if not url:
        return None
    return url.split("#", 1)[0].rstrip("/").lower()


def api_model(model: str) -> str:
    """The `model` field the Agent API wants for a harness model name.

    `perplexity/sonar` -> `perplexity/sonar` (the API rejects a bare `sonar`);
    `perplexity/openai/gpt-6.2-sol` -> `openai/gpt-6.2-sol`.
    """
    name = model_of(model) if model.startswith("perplexity/") else model
    return name if "/" in name else f"perplexity/{name}"


class Perplexity(OpenAI):

    supports_idempotency = False

    name = "perplexity"
    CAPABILITIES = {k: v for k, v in CAPABILITIES.items()
                    if k.startswith("perplexity/")}
    DOCUMENTED = DOCUMENTED

    def url_for(self, body: dict) -> str:
        return API_URL

    def caps(self, model: str, fallback: str | None = None) -> ModelCaps:
        """The table's entry, or the documented one before registration.

        As in the xAI adapter: whether a spec may RUN a model is decided by
        `caps_for` in `spec.resolve`, which still refuses an unregistered one.
        This only lets the probes and the parser work.
        """
        key = model if model.startswith("perplexity/") else f"perplexity/{model}"
        try:
            return super().caps(key, fallback)
        except UnknownModelError:
            return DOCUMENTED

    def build(self, prompt, resolved: dict) -> dict:
        model = resolved.get("model", "perplexity/sonar")
        body = super().build(prompt, {**resolved, "model": model})
        body["model"] = api_model(model)
        body.pop("store", None)
        if resolved.get("search"):
            tool = dict(SEARCH_TOOL)
            if isinstance(resolved["search"], dict):
                tool.update(resolved["search"])
            body["tools"] = [tool]
        return body

    def status(self, body: dict) -> tuple[str, str | None]:
        if isinstance(body, dict) and isinstance(body.get("error"), str):
            return "error", body["error"]
        return super().status(body)

    def parse(self, body: dict):
        parsed = super().parse(body)
        output = body.get("output") or []
        results = self._results(output)
        answer = parsed.answer_text or ""
        citations = self._marker_citations(answer, results, output)
        cited = {c["url"] for c in citations if c["type"] != "link_not_retrieved"}
        sources = [{"url": r.get("url"), "title": r.get("title"),
                    "retrieved": True, "cited": r.get("url") in cited,
                    "is_redirect": False, "tool_use_id": r.get("id"),
                    "caller": "direct"}
                   for r in results.values() if r.get("url")]
        queries = [{"call_id": None, "search": q, "caller": "direct"}
                   for item in output if item.get("type") == "search_results"
                   for q in (item.get("queries") or [None])]
        n_search_items = sum(1 for i in output if i.get("type") == "search_results")
        usage = body.get("usage") or {}
        invocations = (((usage.get("tool_calls_details") or {})
                        .get("search_web") or {}).get("invocation"))
        return dataclasses.replace(
            parsed,
            citations=citations,
            sources=sources,
            queries=queries,
            n_queries=invocations if isinstance(invocations, int)
            else (n_search_items or None),
            n_sources_retrieved=len(sources) if n_search_items else None,
            grounded=bool(n_search_items),
            extra={**parsed.extra,
                   "effort": body.get("effort"),
                   "n_queries_source": ("usage" if isinstance(invocations, int)
                                        else "search_results items"),
                   "cost": usage.get("cost")},
        )

    @staticmethod
    def _results(output: list) -> dict:
        """Every search result, by id. One id space across all searches."""
        out = {}
        for item in output:
            if item.get("type") != "search_results":
                continue
            for r in item.get("results") or []:
                if isinstance(r, dict) and r.get("id") is not None:
                    out.setdefault(r["id"], r)
        return out

    @staticmethod
    def _marker_citations(answer: str, results: dict, output: list) -> list[dict]:
        """One row per `[n]` marker in the answer, with the marker as the quote.

        Offsets are characters into `answer_text`, found here because the API
        gives none. A marker whose id matches no result is kept, with no URL:
        a citation to nothing is worth seeing, not dropping.
        """
        unit = next((i for i, item in enumerate(output)
                     if item.get("type") == "message"), None)
        rows = []
        for m in MARKER.finditer(answer):
            result = results.get(int(m.group(1))) or {}
            rows.append({"unit": unit, "type": "marker", "offset_unit": "char",
                         "start": m.start(), "end": m.end(), "quote": m.group(0),
                         "url": result.get("url"), "title": result.get("title"),
                         "is_redirect": False})
        # A link to a page the search returned is a citation (`link`). A link to
        # any other page is kept too, as `link_not_retrieved`: the model
        # attributing a claim to a page it did not read is worth seeing.
        # MEASURED 2026-12-30: 2 of 5 links were that kind.
        by_url = {_same_page(r.get("url")): r for r in results.values()
                  if r.get("url")}
        for m in LINK.finditer(answer):
            result = by_url.get(_same_page(m.group(2)))
            rows.append({"unit": unit,
                         "type": "link" if result else "link_not_retrieved",
                         "offset_unit": "char",
                         "start": m.start(), "end": m.end(), "quote": m.group(1),
                         "url": result.get("url") if result else m.group(2),
                         "title": result.get("title") if result else None,
                         "is_redirect": False})
        return sorted(rows, key=lambda r: r["start"])
