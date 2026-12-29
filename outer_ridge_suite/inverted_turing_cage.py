"""Context-Cage Diagnostics & UCSD 5-Question Inverted Turing Adjudicator."""
from __future__ import annotations

import re
import statistics
from typing import Any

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


def audit_context_cage(turns: list[str], seed_metaphors: list[str] | None = None) -> dict[str, Any]:
    if not turns:
        return {"caged": False, "tells": [], "recommended_breaker": None}
    lower_turns = [t.lower() for t in turns]
    glue_hits = sum(sum(t.count(p) for p in DIPLOMATIC_GLUE) for t in lower_turns)

    lengths = [len(re.findall(r"\S+", t)) for t in turns]
    cv = (statistics.pstdev(lengths) / max(1.0, statistics.mean(lengths))) if len(lengths) >= 3 else 1.0
    cadence_locked = len(turns) >= 3 and cv < 0.08

    metaphor_stretched = False
    if seed_metaphors and len(lower_turns) >= 3:
        late = " ".join(lower_turns[-2:])
        metaphor_stretched = sum(1 for m in seed_metaphors if m.lower() in late) >= 2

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
    if not answers:
        raise ValueError("At least one response required")
    over_limit = sum(1 for a in answers if len(a) > 300)
    joined = " ".join(answers).lower()
    hedge_count = sum(joined.count(h) for h in ("perhaps", "as an", "certainly", "it depends", "both sides"))
    concrete_markers = len(re.findall(r"\b(\d+|am|pm|tuesday|coffee|rain|truck|desk|cold|broke)\b", joined))
    grounding = min(1.0, 0.35 + 0.12 * concrete_markers)
    texture = max(0.0, 1.0 - 0.25 * hedge_count)
    compression = max(0.0, 1.0 - 0.20 * over_limit)
    composite = round((grounding + texture + compression) / 3.0, 4)
    return {
        "answers_evaluated": len(answers),
        "char_cap_violations": over_limit,
        "situational_grounding": round(grounding, 4),
        "socio_emotional_texture": round(texture, 4),
        "linguistic_compression": round(compression, 4),
        "witness_authenticity_index": composite,
    }
