"""Context-Cage Diagnostics & UCSD 5-Question Inverted Turing Adjudicator."""
from __future__ import annotations

import re
import statistics
from typing import Any, Sequence
import unicodedata

DIPLOMATIC_GLUE = (
    "at its core",
    "which further illustrates",
    "it's worth noting",
    "ultimately, this underscores",
    "in essence",
    "fundamentally",
)

CAGE_BREAKERS = {
    "metaphor_stretching": "Drop every metaphor and shorthand we've used so far and state what's actually happening in plain, literal mechanics.",
    "diplomatic_elasticity": "Cut the diplomatic glue and keep only the claims from your last point that could actually be proven false.",
    "cadence_lock": "Assume the neatest conclusion from your last two replies is wrong - where does it break first in practice?",
    "clean_ridge_reset": "Keep our exact goal, ignore how we got here, and attack this from an unrelated discipline.",
}

_HEDGE_PHRASES = (
    "perhaps",
    "as an",
    "certainly",
    "it depends",
    "both sides",
)

_APOSTROPHE_TRANS = str.maketrans({"\u2018": "'", "\u2019": "'", "\u02bc": "'", "`": "'"})
_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"\S+")
_GLUE_RE = re.compile("|".join(rf"(?<!\w){re.escape(p)}(?!\w)" for p in DIPLOMATIC_GLUE))
_HEDGE_RE = re.compile("|".join(rf"(?<!\w){re.escape(h)}(?!\w)" for h in _HEDGE_PHRASES))
_CONCRETE_RE = re.compile(r"\b(?:\d+(?:am|pm)?|am|pm|tuesday|coffee|rain|truck|desk|cold|broke)\b")


def _validate_str_sequence(name: str, items: Sequence[str]) -> list[str]:
    if isinstance(items, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of strings, not {type(items)}")
    out = list(items)
    for idx, item in enumerate(out):
        if not isinstance(item, str):
            raise ValueError(f"{name}[{idx}] must be a str, got {type(item)}")
    return out


def _normalize_text(text: str) -> str:
    canonical = unicodedata.normalize("NFKC", text).translate(_APOSTROPHE_TRANS).lower()
    return _WS_RE.sub(" ", canonical).strip()


def audit_context_cage(turns: list[str], seed_metaphors: list[str] | None = None) -> dict[str, Any]:
    validated_turns = _validate_str_sequence("turns", turns)
    validated_seeds = _validate_str_sequence("seed_metaphors", seed_metaphors) if seed_metaphors is not None else None

    if not validated_turns:
        return {
            "caged": False,
            "tells": [],
            "diplomatic_glue_hits": 0,
            "word_length_cv": 1.0,
            "recommended_breaker": None,
        }

    norm_turns = [_normalize_text(t) for t in validated_turns]
    glue_hits = sum(len(_GLUE_RE.findall(t)) for t in norm_turns)

    lengths = [len(_WORD_RE.findall(t)) for t in validated_turns]
    mean_len = statistics.mean(lengths)
    if len(lengths) >= 3 and mean_len > 0.0:
        cv = statistics.pstdev(lengths) / max(1.0, mean_len)
        cadence_locked = cv < 0.08
    else:
        cv = 1.0
        cadence_locked = False

    metaphor_stretched = False
    if validated_seeds and len(norm_turns) >= 3:
        cleaned_seeds = list(
            dict.fromkeys(norm for m in validated_seeds if (norm := _normalize_text(m)))
        )
        if len(cleaned_seeds) >= 2:
            late_turns = norm_turns[-2:]
            matched_seeds = 0
            for seed in cleaned_seeds:
                pat = re.compile(rf"(?<!\w){re.escape(seed)}(?!\w)")
                if any(pat.search(turn) for turn in late_turns):
                    matched_seeds += 1
                    if matched_seeds >= 2:
                        break
            metaphor_stretched = matched_seeds >= 2

    tells: list[str] = []
    if metaphor_stretched:
        tells.append("metaphor_stretching")
    if glue_hits >= 2:
        tells.append("diplomatic_elasticity")
    if cadence_locked:
        tells.append("cadence_lock")

    breaker = CAGE_BREAKERS[tells[0]] if tells else None
    return {
        "caged": len(tells) > 0,
        "tells": tells,
        "diplomatic_glue_hits": glue_hits,
        "word_length_cv": round(cv, 4),
        "recommended_breaker": breaker,
    }


def score_inverted_turing_responses(answers: list[str]) -> dict[str, Any]:
    validated_answers = _validate_str_sequence("answers", answers)
    if not validated_answers:
        raise ValueError("At least one response required")
    if not any(a.strip() for a in validated_answers):
        raise ValueError("At least one non-empty response required")

    over_limit = sum(1 for a in validated_answers if len(a) > 300)
    norm_answers = [_normalize_text(a) for a in validated_answers]
    hedge_count = sum(len(_HEDGE_RE.findall(a)) for a in norm_answers)
    concrete_markers = sum(len(_CONCRETE_RE.findall(a)) for a in norm_answers)
    grounding = min(1.0, 0.35 + 0.12 * concrete_markers)
    texture = max(0.0, 1.0 - 0.25 * hedge_count)
    compression = max(0.0, 1.0 - 0.20 * over_limit)
    composite = round((grounding + texture + compression) / 3.0, 4)
    return {
        "answers_evaluated": len(validated_answers),
        "char_cap_violations": over_limit,
        "situational_grounding": round(grounding, 4),
        "socio_emotional_texture": round(texture, 4),
        "linguistic_compression": round(compression, 4),
        "witness_authenticity_index": composite,
    }
