"""Registering a model the capability table does not know yet.

A spec that names an unknown model used to stop at `UnknownModelError`, and
the way past it was to measure the model by hand and paste an entry into
`capabilities.py`. Now `load_investigation` offers to do it:

    openai/gpt-6.2-sol hasn't been registered yet. Register it now? [y/n]

Yes runs the standard qualification (`drift/characterise.py`, about a dozen
calls), builds an entry, and saves it to the registry file, so the model is
known from then on, in every session (see `registry_file` for where).

**What an entry is made of.** The probes measure what they can: whether
reasoning can be turned off, whether a sampling parameter is rejected, whether
search works and what it returns, and the accepted reasoning levels. Every
other field is copied from the closest model of the same provider already in
the table (or, for a provider's first model, from the entry its adapter wrote
from the documentation), and its evidence says `inherited:<that model>`, so `provisional()`
lists it. Nothing is guessed silently: a field is either measured on this model
or labelled as borrowed.

**What it will not do.** It will not register a model whose provider has no
adapter — there is no code to call it with, and nothing to borrow from. And it will not register a model the
API does not answer for: a typo in the model name fails every probe, and that
is refused rather than saved.
"""

from __future__ import annotations

import dataclasses
import json
import os
import pathlib
import sys
from datetime import datetime, timezone

from . import paths
from .capabilities import CAPABILITIES, ModelCaps, known_models, register_model

__all__ = ["ensure_registered", "qualify", "registered_models", "registry_file"]

# The fields the probes can actually establish. Everything else is borrowed.
_MEASURABLE = ("reasoning_off", "reasoning_levels", "sampling_meaningful",
               "sampling_silently_ignored", "search", "page_age",
               "citation_offsets")

# The parameter whose accepted values ARE the model's reasoning levels.
_LEVEL_PARAMETER = {"openai": "reasoning.effort",
                    "xai": "reasoning.effort",
                    "perplexity": "reasoning.effort",
                    "anthropic": "output_config.effort",
                    "gemini": "generation_config.thinking_level"}


REGISTRY_FOLDER = "Models"


def registry_file() -> pathlib.Path:
    """Where registered models are saved: ONE file, whichever base is active.

    A project can have its own base (a project folder can carry its own
    Output Log), so a registry beside the runs would split: a model registered
    while working on one project would be unknown in the next. Instead:

    1. `MACHINE_PSYCH_REGISTRY`, if set — a full path to the file.
    2. Otherwise `Models/model_registry.json` in the nearest folder, starting at
       the base and walking up, that has a `Models/` folder. On a research
       folder with projects under it, every project finds the same one.
    3. Otherwise `<base>/Models/model_registry.json` — or beside the checkout,
       if the base is the checkout.

    The walk never stops inside the code checkout, so a session that never
    called `set_base` (base = the checkout) cannot write it into the code. And
    not in the repo at all: a Colab checkout is cloned fresh each session, so a
    file there would be lost.
    """
    override = os.environ.get("MACHINE_PSYCH_REGISTRY")
    if override:
        return pathlib.Path(override)
    checkout = pathlib.Path(__file__).resolve().parents[1]
    base = pathlib.Path(paths.BASE).resolve()
    for folder in (base, *base.parents):
        if folder == checkout or checkout in folder.parents:
            continue
        if (folder / REGISTRY_FOLDER).is_dir():
            return folder / REGISTRY_FOLDER / "model_registry.json"
    if base == checkout or checkout in base.parents:
        base = checkout.parent
    return base / REGISTRY_FOLDER / "model_registry.json"


def registered_models() -> dict:
    """Everything in the registry file: {model: {"caps": ..., "registration": ...}}."""
    f = registry_file()
    if not f.exists():
        return {}
    try:
        return json.loads(f.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise RuntimeError(
            f"the model registry at {f} cannot be read ({e}). Fix or remove "
            f"it; models registered there are unknown until it reads.") from e


def _caps_from_json(entry: dict) -> ModelCaps:
    values = dict(entry)
    values["reasoning_levels"] = tuple(values.get("reasoning_levels") or ())
    return ModelCaps(**values)


def load_registered(model: str) -> ModelCaps | None:
    """Put a model saved in the registry into this session's table, if it is there."""
    entry = registered_models().get(model)
    if entry is None:
        return None
    caps = _caps_from_json(entry["caps"])
    register_model(model, caps, persist_hint=False)
    return caps


def _closest(model: str) -> str | None:
    """The table's nearest relative of `model`: same provider, longest shared name.

    `gpt-6.2-sol` shares more with `gpt-6-astra` than with `gpt-5.6-sol`; a tie
    goes to the most recently measured, which is the likelier successor.

    On a provider that hosts other makers' models (Perplexity), a sibling from
    the same maker comes first: `perplexity/hydra-1-flash` shares no letters
    with anything, and should borrow from `perplexity/sonar`, Perplexity's own,
    not from `perplexity/openai/gpt-6.2-sol`.
    """
    provider, short = model.split("/", 1)
    siblings = [m for m in known_models(provider) if m in CAPABILITIES]
    if not siblings:
        return None

    def shared(other: str) -> int:
        """Characters in common at the start of the two names."""
        n = 0
        for a, b in zip(short, other.split("/", 1)[1], strict=False):
            if a != b:
                break
            n += 1
        return n

    def maker(name: str) -> str | None:
        """`openai` for `openai/gpt-6-luna`; None for a provider's own model."""
        return name.split("/", 1)[0] if "/" in name else None

    return max(siblings, key=lambda m: (maker(m.split("/", 1)[1]) == maker(short),
                                        shared(m), CAPABILITIES[m].measured_on))


def _characterise():
    """The probe script, imported from the checkout's `drift/` folder."""
    try:
        from drift.characterise import characterise
    except ImportError:
        root = pathlib.Path(__file__).resolve().parents[1]
        if not (root / "drift" / "characterise.py").exists():
            raise RuntimeError(
                "registering a model needs drift/characterise.py, which is in the "
                "repo checkout but not in an installed package. Run from the "
                "checkout.") from None
        sys.path.insert(0, str(root))
        from drift.characterise import characterise
    return characterise


def qualify(model: str, dispatch=None) -> tuple[ModelCaps, dict]:
    """Measure `model` and build its entry. Sends about a dozen calls.

    Returns the entry and a registration record saying what was measured, what
    was borrowed and from which model. Saves nothing; `ensure_registered` does.
    """
    if "/" not in model:
        raise ValueError(f"{model!r} is not 'provider/model'")
    provider = model.split("/", 1)[0]
    sibling = _closest(model)
    if sibling is not None:
        base, source = CAPABILITIES[sibling], sibling
    else:
        # A provider's first model: no sibling to borrow from, so the adapter's
        # entry written from the documentation stands in, labelled as such.
        from .providers import PROVIDERS
        adapter = PROVIDERS.get(provider)
        base = getattr(adapter, "DOCUMENTED", None)
        source = f"{provider}-documented"
        if base is None:
            raise RuntimeError(
                f"{model!r} cannot be registered automatically: the harness has "
                f"no models for provider {provider!r} to borrow unmeasured fields "
                f"from, and no adapter entry written from its documentation.")

    result = _characterise()(model, dispatch=dispatch)
    statuses = result.get("statuses") or []
    if not any(s == 200 for s in statuses):
        raise RuntimeError(
            f"{model!r} answered none of the qualification calls "
            f"(HTTP {sorted(set(statuses))}). Check the model name and the API key; "
            f"nothing was registered. Notes: {result['notes']}")

    measured = {k: v for k, v in result["measured"].items()
                if not k.startswith("_")}
    values = {f.name: getattr(base, f.name) for f in dataclasses.fields(ModelCaps)}
    evidence = {f: f"inherited:{source}" for f in values
                if f not in ("evidence", "measured_on", "notes")}

    took: list[str] = []
    for field in _MEASURABLE:
        value = measured.get(field)
        if value is None:
            continue
        if field in ("page_age", "citation_offsets") and not measured.get("search"):
            continue          # only meaningful when the grounded probe searched
        values[field] = value
        evidence[field] = "single"
        took.append(field)

    # Reasoning levels, from the rejection message for a bogus level — but only
    # if the message lists THIS model's set. A list equal to the schema-wide
    # enum says nothing about the model, so the sibling's levels stand.
    from .capabilities import ENUMS
    parameter = _LEVEL_PARAMETER.get(provider)
    offered = set((result["measured"].get("_enums") or {}).get(parameter) or ())
    schema = tuple(ENUMS.get(provider, {}).get(parameter, ()))
    if offered and offered != set(schema):
        # In the schema's order (weakest first), not the order a message used.
        levels = tuple([v for v in schema if v in offered]
                       + sorted(offered - set(schema)))
        if (provider == "anthropic" and values.get("reasoning_off")
                and "off" not in levels):
            levels = ("off", *levels)
        values["reasoning_levels"] = levels
        evidence["reasoning_levels"] = "single"
        took.append("reasoning_levels")

    today = datetime.now(timezone.utc).date().isoformat()
    values["evidence"] = evidence
    values["measured_on"] = today
    values["notes"] = (
        f"AUTO-REGISTERED {today}. Measured on this model: "
        f"{', '.join(took) or 'nothing beyond a successful call'}. Every other "
        f"field is inherited from {source}. Probe notes: "
        + " ".join(result["notes"]))
    caps = ModelCaps(**values)
    record = {"registered_at": datetime.now(timezone.utc).isoformat(),
              "inherited_from": source, "measured": took,
              "probe_notes": result["notes"], "harness": paths.provenance()}
    return caps, record


def _save(model: str, caps: ModelCaps, record: dict) -> None:
    f = registry_file()
    entries = registered_models()
    entries[model] = {"caps": dataclasses.asdict(caps), "registration": record}
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(entries, indent=2, default=str), encoding="utf-8")
    tmp.replace(f)


def _ask(model: str) -> bool:
    prompt = (f"{model} hasn't been registered yet. Register it now? It sends "
              f"about a dozen short calls. [y/n] ")
    try:
        answer = input(prompt)
    except (EOFError, OSError):
        # No one to ask — a script or a scheduled run. Say how to answer ahead.
        raise RuntimeError(
            f"{model} hasn't been registered, and there is no one to ask. Pass "
            f"`register=True` to `load_investigation` to register it "
            f"automatically, or run `mp.ensure_registered({model!r})`.") from None
    return answer.strip().lower() in ("y", "yes")


def ensure_registered(model: str, *, register="ask", dispatch=None) -> ModelCaps:
    """Make `model` known: from the table, from the registry, or by registering it.

    `register="ask"` asks first; `True` registers without asking; `False`
    refuses, as the harness always used to.
    """
    if model in CAPABILITIES:
        return CAPABILITIES[model]
    saved = load_registered(model)
    if saved is not None:
        return saved
    from .capabilities import UnknownModelError, caps_for
    if register is False:
        return caps_for(model)            # raises, with the manual procedure
    if register == "ask" and not _ask(model):
        raise UnknownModelError(f"{model!r} was not registered, so it cannot run.")
    print(f"  registering {model} …", flush=True)
    caps, record = qualify(model, dispatch=dispatch)
    register_model(model, caps, persist_hint=False)
    _save(model, caps, record)
    print(f"  registered {model}: measured {', '.join(record['measured']) or '—'}; "
          f"the rest inherited from {record['inherited_from']}. "
          f"Saved to {registry_file()}")
    return caps
