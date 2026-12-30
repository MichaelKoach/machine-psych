"""xAI (Grok).

Built on the OpenAI adapter, because xAI's Responses API copies OpenAI's
request and response shapes: `input`, `instructions`, `reasoning.effort`,
`output` items of type `message`, `reasoning` and `web_search_call`, and
`url_citation` annotations with character offsets. What differs is kept here.

**Written from the documentation, not yet from a recorded response.** Every
difference below comes from docs.x.ai as of December 2026. The first
registration (`mp.ensure_registered("xai/grok-4.7")`) is the first real call,
and its notes say what the probes found; the recorded fixtures that test this
parser come after that. Until then, a parse that comes back empty is more
likely this module's mistake than the model's behaviour.

The differences:

**Search is two tools.** The Grok app searches the web and X, so `search=True`
turns on both `web_search` and `x_search`, which is the app's experience.
`search={"x_search": False}` keeps the web only, for a comparison that must
match the other providers' single web tool. X activity arrives as
`custom_tool_call` items, and its counts in `usage.server_side_tool_usage_details`
are kept in `extra`.

**No reasoning-off arm, and no readable reasoning.** grok-4.7 takes `low`,
`medium`, `high` (its default) and `xhigh`; only grok-4.3 accepts `none`. Its
reasoning comes back encrypted only.

**Inline citations are in the answer text** by default, as `[[1]](url)` markdown
links, with `url_citation` annotations whose `title` is the number. That is the
app's format, so it is left on.

**Errors may be a string.** `{"error": "message"}` as well as OpenAI's
`{"error": {"type": ..., "message": ...}}`.
"""

from __future__ import annotations

import dataclasses

from ..capabilities import CAPABILITIES, ModelCaps, UnknownModelError
from .openai import OpenAI

__all__ = ["XAI"]

API_URL = "https://api.x.ai/v1/responses"

WEB_SEARCH = {"type": "web_search"}
X_SEARCH = {"type": "x_search"}

# What the documentation says about grok-4.7, as an entry the registration
# probes start from. It is NOT a model in the table: naming xai/grok-4.7 still
# asks to register it, and the probes overwrite what they can measure. Every
# field is labelled `inherited:xai-documented`, so `provisional()` lists all of
# it until a measurement replaces it.
DOCUMENTED = ModelCaps(
    reasoning_off=False,
    reasoning_levels=("low", "medium", "high", "xhigh"),
    readable_reasoning=False,
    verbosity=False,
    combined_token_budget=False,
    search=True,
    search_conditional=True,
    domain_filter="param",
    max_tool_calls=False,
    page_age=False,
    retrieval_set=False,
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
    notes=("From docs.x.ai, December 2026: reasoning efforts low/medium/high "
           "(default)/xhigh, none only on grok-4.3; reasoning returned encrypted "
           "only; web_search with allowed_domains or excluded_domains (max 5 "
           "each) and user_location; inline [[N]](url) citations with "
           "url_citation annotations at character offsets. tokens_per_query is "
           "OpenAI's figure, a placeholder for the cost estimate only."),
)


class XAI(OpenAI):

    # Not confirmed for xAI. Claiming it would make a retry look safe while it
    # quietly paid twice.
    supports_idempotency = False

    name = "xai"
    CAPABILITIES = {k: v for k, v in CAPABILITIES.items() if k.startswith("xai/")}
    DOCUMENTED = DOCUMENTED

    def url_for(self, body: dict) -> str:
        return API_URL

    def caps(self, model: str, fallback: str | None = None) -> ModelCaps:
        """The table's entry, or the documented one for a model not yet registered.

        Building and parsing need SOME entry, and before the first registration
        there is none. That is safe here, unlike in `caps_for`: what decides
        whether a spec may RUN a model is `caps_for` in `spec.resolve`, which
        still refuses an unregistered one. This only lets the qualification
        probes and the parser work.
        """
        try:
            return super().caps(model, fallback)
        except UnknownModelError:
            return DOCUMENTED

    def build(self, prompt, resolved: dict) -> dict:
        search = resolved.get("search")
        body = super().build(prompt, {**resolved, "search": None})
        # Not documented for xAI, and an unknown field risks rejecting every
        # call. xAI keeps responses server-side for a time regardless.
        body.pop("store", None)
        if search:
            web = dict(WEB_SEARCH)
            with_x = True
            if isinstance(search, dict):
                options = dict(search)
                with_x = options.pop("x_search", True)
                web.update(options)
            body["tools"] = [web, dict(X_SEARCH)] if with_x else [web]
            # Every page each search returned, not only the cited ones: the
            # retrieval set, if the API honours it as documented.
            body["include"] = ["web_search_call.action.sources"]
        return body

    def status(self, body: dict) -> tuple[str, str | None]:
        if isinstance(body, dict) and isinstance(body.get("error"), str):
            code = str(body.get("code") or "")
            message = body["error"]
            transient = any(word in (code + " " + message).lower()
                            for word in ("rate limit", "overloaded",
                                         "unavailable", "internal"))
            return ("unavailable" if transient else "error"), f"{code}: {message}"
        return super().status(body)

    def parse(self, body: dict):
        parsed = super().parse(body)
        output = body.get("output") or []
        usage = body.get("usage") or {}

        sources, n_retrieved = list(parsed.sources), parsed.n_sources_retrieved
        retrieved = self._retrieved(output)
        # Only once the table says this model reports a retrieval set. Until a
        # recorded response shows `action.sources` arriving as documented, the
        # count stays in `extra`, and the side table makes no claim.
        caps = self.caps(body.get("model") or "grok-4.7")
        if retrieved and caps.retrieval_set:
            seen = {r["url"] for r in retrieved}
            sources = [{**row, "retrieved": row["url"] in seen} for row in sources]
            cited = {row["url"] for row in sources}
            sources += [row for row in retrieved if row["url"] not in cited]
            n_retrieved = len(retrieved)

        # X searches are `custom_tool_call` items, one per function the model
        # chose (keyword search, user search, thread fetch...).
        x_calls = [i for i in output if i.get("type") == "custom_tool_call"]
        queries = list(parsed.queries) + [
            {"call_id": i.get("id"), "search": i.get("input") or i.get("arguments"),
             "caller": f"x_search:{i.get('name')}"} for i in x_calls]
        grounded = (None if parsed.grounded is None
                    else parsed.grounded or bool(x_calls))

        return dataclasses.replace(
            parsed, sources=sources, n_sources_retrieved=n_retrieved,
            queries=queries, grounded=grounded,
            extra={**parsed.extra,
                   "n_x_search_calls": len(x_calls),
                   "server_side_tool_usage": (
                       usage.get("server_side_tool_usage_details")
                       or body.get("server_side_tool_usage")),
                   "citations_all": body.get("citations"),
                   "n_action_sources": len(retrieved)})

    @staticmethod
    def _retrieved(output: list) -> list[dict]:
        """Pages each web search returned, from `action.sources`, deduplicated."""
        rows, seen = [], set()
        for item in output:
            if item.get("type") != "web_search_call":
                continue
            for src in (item.get("action") or {}).get("sources") or []:
                url = src.get("url") if isinstance(src, dict) else src
                if not url or url in seen:
                    continue
                seen.add(url)
                rows.append({"url": url,
                             "title": src.get("title") if isinstance(src, dict) else None,
                             "retrieved": True, "cited": False,
                             "is_redirect": False,
                             "tool_use_id": item.get("id"), "caller": "direct"})
        return rows
