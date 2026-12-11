import json
import re
import socket
import urllib.error
import urllib.request

from backend.config import settings
from backend.services.semantic_search import detect_query_intent, semantic_search

MAX_PASSAGE_CHARS = 1200

_INSUFFICIENT_PHRASES = (
    "insufficient evidence",
    "not enough information",
    "do not contain",
    "does not contain",
    "does not provide",
    "do not provide",
    "not mentioned in the provided",
    "not stated in the provided",
    "cannot determine from the provided",
    "cannot be answered from the provided",
    "no evidence in the provided",
)


def _intent_guidance(intent: dict) -> str:
    """Build concise query-specific instructions from detected intent flags."""
    instructions = []

    if intent.get("formula"):
        instructions.append(
            "- Formula request: Inspect EVERY passage [S1]..[Sn] for equations or "
            "expressions. Quote exact formulas verbatim with [S#] (Page P). Never "
            "claim a formula is absent if any passage contains it."
        )
    if intent.get("definition"):
        instructions.append(
            "- Definition request: Lead with the direct textbook definition cited "
            "with [S#] (Page P), followed by any supported clarifying details."
        )
    if intent.get("comparison"):
        instructions.append(
            "- Comparison request: Present point-by-point differences supported by "
            "the passages with [S#] (Page P). Explicitly note if details for one "
            "concept are missing."
        )
    if intent.get("calculation"):
        instructions.append(
            "- Numerical/calculation request: Structure into Given values, "
            "Applicable Formula [S#] (Page P), Step-by-step Substitution, and Final "
            "Answer with units. Do not invent missing values or constants."
        )
    if intent.get("derivation"):
        instructions.append(
            "- Derivation request: Present each derivation step in order from the "
            "cited passages [S#] (Page P). State clearly if intermediate steps or "
            "referenced figures are omitted."
        )

    if not instructions:
        instructions.append(
            "- General explanation: Summarize direct textbook facts with [S#] "
            "(Page P) first, then provide clear student-friendly reasoning."
        )

    return "\n".join(instructions)


def build_grounded_prompt(
    query: str,
    passages: list[dict],
    intent: dict | None = None,
) -> str:
    """Build a compact, strictly grounded prompt with intent and citation rules."""
    resolved_intent = intent if intent is not None else detect_query_intent(query)

    formatted_passages = []
    for index, passage in enumerate(passages, 1):
        glyph_note = (
            " | Note: contains unresolved math glyph(s)"
            if passage.get("unresolved_glyph_count", 0) > 0
            else ""
        )
        snippet = passage.get("text", "").strip()[:MAX_PASSAGE_CHARS]
        formatted_passages.append(
            f"[S{index}] Page {passage.get('page_number', 'unknown')} "
            f"| Type: {passage.get('passage_type', 'general')}{glyph_note}\n"
            f"{snippet}"
        )

    context = "\n\n".join(formatted_passages)
    guidance = _intent_guidance(resolved_intent)

    return f"""You are SAHA, a textbook study assistant.

Answer the student's question using ONLY the textbook passages below.

Core Rules:
1. Base every factual claim, formula, and value strictly on the passages below. Do NOT use outside knowledge or invent missing formulas/values.
2. Cite every claim and formula with both source marker and page, e.g. [S1] (Page 16). Never invent a source marker outside [S1]..[S{len(passages)}].
3. Clearly distinguish **Direct Textbook Evidence** (what the cited passages explicitly state) from **Explanation / Reasoning** (worked arithmetic or logical explanation connecting those passages).
4. Scan ALL passages before stating information is missing; never say a formula is absent if a passage contains it.
5. If passages contradict each other, report the discrepancy explicitly and cite each conflicting passage.
6. If evidence is insufficient to answer the question (or part of it), state clearly what is missing and cite the checked passages (e.g. [S1] (Page ...)).
7. Do not claim to have viewed diagrams or figures when only text references appear. If a passage has unresolved math glyphs, state that the symbol is unreadable rather than guessing.

Task Guidance:
{guidance}

QUESTION:
{query}

TEXTBOOK EVIDENCE:
{context}

Respond clearly with **Direct Textbook Evidence** and **Explanation / Reasoning**, including [S#] (Page P) citations."""


def check_ollama_status(timeout: float = 2.0) -> dict:
    """Probe the configured Ollama server and model availability without raising."""
    ollama_url = settings.OLLAMA_URL.rstrip("/")
    configured_model = settings.OLLAMA_MODEL
    request = urllib.request.Request(f"{ollama_url}/api/tags", method="GET")

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
        models_list = [
            entry.get("name", "")
            for entry in payload.get("models", [])
            if isinstance(entry, dict) and entry.get("name")
        ]
        model_available = configured_model in models_list or any(
            name.split(":")[0] == configured_model.split(":")[0]
            for name in models_list
            if ":" not in configured_model
        )
        return {
            "status": "available" if model_available else "model_missing",
            "server_status": "available",
            "model_status": "installed" if model_available else "missing",
            "url": ollama_url,
            "configured_model": configured_model,
            "model_available": model_available,
        }
    except urllib.error.HTTPError as exc:
        return {
            "status": "unavailable",
            "server_status": "unavailable",
            "model_status": "unknown",
            "url": ollama_url,
            "configured_model": configured_model,
            "model_available": False,
            "detail": f"Ollama HTTP {exc.code}",
        }
    except (urllib.error.URLError, TimeoutError, socket.timeout, json.JSONDecodeError) as exc:
        return {
            "status": "unavailable",
            "server_status": "unavailable",
            "model_status": "unknown",
            "url": ollama_url,
            "configured_model": configured_model,
            "model_available": False,
            "detail": str(getattr(exc, "reason", exc)),
        }


def call_ollama(prompt: str) -> str:
    """Call the local Ollama generation API with bounded timeout and error mapping."""
    ollama_url = settings.OLLAMA_URL.rstrip("/")
    ollama_model = settings.OLLAMA_MODEL
    ollama_timeout = int(settings.OLLAMA_TIMEOUT)

    payload = {
        "model": ollama_model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.1, "num_predict": 700},
    }

    request = urllib.request.Request(
        f"{ollama_url}/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=ollama_timeout) as response:
            raw_body = response.read().decode("utf-8")
            data = json.loads(raw_body)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"Ollama HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Ollama unavailable: {exc.reason}") from exc
    except (TimeoutError, socket.timeout) as exc:
        raise RuntimeError(
            f"Ollama generation timed out after {ollama_timeout}s."
        ) from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError("Ollama returned invalid JSON.") from exc

    answer = str(data.get("response", "")).strip()
    if not answer:
        raise RuntimeError("Ollama returned an empty response.")

    return answer


def _is_insufficient_evidence_response(answer: str) -> bool:
    lower = answer.lower()
    return any(phrase in lower for phrase in _INSUFFICIENT_PHRASES)


def generate_grounded_answer(
    query: str,
    top_k: int = 5,
    resource_id: str | None = None,
) -> dict:
    """Retrieve textbook passages, generate a cited answer, and validate source markers."""
    passages = semantic_search(
        query=query,
        top_k=top_k,
        resource_id=resource_id,
    )

    intent = detect_query_intent(query)
    active_intent = [key for key, enabled in intent.items() if enabled]
    ollama_model = settings.OLLAMA_MODEL

    if not passages:
        return {
            "answer": "No relevant indexed textbook passages were found.",
            "grounded": False,
            "citation_validation": "no_passages",
            "evidence_status": "insufficient",
            "intent": active_intent,
            "model": ollama_model,
            "retrieved_count": 0,
            "sources": [],
        }

    prompt = build_grounded_prompt(query, passages, intent=intent)
    answer = call_ollama(prompt)

    valid = {f"S{i}" for i in range(1, len(passages) + 1)}
    cited = {f"S{x}" for x in re.findall(r"\[S(\d+)\]", answer)}
    invalid = cited - valid
    insufficient = _is_insufficient_evidence_response(answer)

    sources = [
        {
            "source_id": f"S{i}",
            "resource_id": p["resource_id"],
            "chunk_id": p["chunk_id"],
            "page_number": p["page_number"],
            "passage_type": p["passage_type"],
            "retrieval_score": p["score"],
            "unresolved_glyph_count": p.get("unresolved_glyph_count", 0),
            "excerpt": p["text"][:500],
        }
        for i, p in enumerate(passages, 1)
    ]

    if invalid:
        return {
            "answer": (
                "The model response cited unknown source markers. "
                "It is not being presented as a grounded answer."
            ),
            "grounded": False,
            "citation_validation": "failed",
            "evidence_status": "invalid_citations",
            "intent": active_intent,
            "model": ollama_model,
            "retrieved_count": len(passages),
            "sources": sources,
        }

    if not cited:
        if insufficient:
            return {
                "answer": answer,
                "grounded": False,
                "citation_validation": "insufficient_evidence",
                "evidence_status": "insufficient",
                "intent": active_intent,
                "model": ollama_model,
                "retrieved_count": len(passages),
                "sources": sources,
            }

        return {
            "answer": (
                "The model response did not contain valid textbook citations. "
                "It is not being presented as a grounded answer."
            ),
            "grounded": False,
            "citation_validation": "failed",
            "evidence_status": "unverified",
            "intent": active_intent,
            "model": ollama_model,
            "retrieved_count": len(passages),
            "sources": sources,
        }

    warnings = []
    cited_indices = {int(marker[1:]) for marker in cited}
    if any(passages[idx - 1].get("unresolved_glyph_count", 0) > 0 for idx in cited_indices):
        warnings.append(
            "One or more cited passages contain unresolved mathematical glyphs."
        )

    return {
        "answer": answer,
        "grounded": not insufficient,
        "citation_validation": "source_markers_validated_only",
        "verification_note": (
            "Citation markers [S#] match retrieved passage IDs; "
            "factual accuracy is not independently verified."
        ),
        "evidence_status": "insufficient" if insufficient else "supported",
        "intent": active_intent,
        "warnings": warnings,
        "model": ollama_model,
        "retrieved_count": len(passages),
        "sources": sources,
    }
