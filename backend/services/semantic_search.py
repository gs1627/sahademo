from collections import Counter
from functools import lru_cache
import math
import re
import unicodedata

from qdrant_client import models

from backend.services.embedding import MODEL_NAME, embed_query_text, get_embedding_model
from backend.services.vector_store import COLLECTION_NAME, qdrant_session

COLLECTION = COLLECTION_NAME

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were",
    "what", "how", "why", "when", "where", "which",
    "and", "or", "of", "to", "in", "on", "for",
    "with", "by", "does", "do", "did", "it", "its",
    "be", "as", "at", "from", "that", "this",
    "remain", "remains", "stays", "between",
    "electrical", "explain", "describe", "define",
    "show", "please", "can", "could"
}

CORE_TERM_WEIGHTS = {
    "power": 4.0,
    "resistivity": 3.0,
    "parallel": 2.5,
    "series": 2.5,
    "ohm": 2.5,
    "resistance": 2.0,
    "conductance": 2.0,
    "equivalent": 2.0,
    "voltage": 1.5,
    "current": 1.5,
    "law": 1.5,
    "formula": 2.0,
    "equation": 2.0,
}

EXPLANATORY_PHRASES = (
    "is defined as",
    "may be defined",
    "is known as",
    "is called",
    "is given by",
    "can be expressed",
    "according to",
    "hence",
    "therefore",
    "it follows that",
)

EXERCISE_PHRASES = (
    "tutorial problems",
    "exercise problems",
    "multiple choice questions",
    "find the value",
    "calculate the value",
    "answer the following",
)

# get_embedding_model is imported from backend.services.embedding to share one cached instance.

@lru_cache(maxsize=4096)
def _tokenize_cached(text: str) -> tuple[str, ...]:
    raw_tokens = re.findall(r"[A-Za-z0-9]+", text.lower())
    return tuple(
        token for token in raw_tokens
        if len(token) > 1 and token not in STOPWORDS
    )


def tokenize(text):
    return list(_tokenize_cached(text))

def bm25_scores(query, documents, k1=1.5, b=0.75):
    query_tokens = tokenize(query)

    if not query_tokens or not documents:
        return {}

    query_frequencies = Counter(query_tokens)

    tokenized_docs = {
        chunk_id: tokenize(payload.get("text", ""))
        for chunk_id, payload in documents.items()
    }

    document_count = len(tokenized_docs)

    document_lengths = {
        chunk_id: len(tokens)
        for chunk_id, tokens in tokenized_docs.items()
    }

    average_length = (
        sum(document_lengths.values()) / document_count
        if document_count else 0
    )

    document_frequencies = Counter()
    for tokens in tokenized_docs.values():
        document_frequencies.update(set(tokens))

    scores = {}

    for chunk_id, tokens in tokenized_docs.items():
        frequencies = Counter(tokens)
        length = document_lengths[chunk_id]
        score = 0.0

        for term, query_frequency in query_frequencies.items():
            frequency = frequencies.get(term, 0)

            if frequency == 0:
                continue

            df = document_frequencies[term]
            idf = math.log(
                1 + (document_count - df + 0.5) / (df + 0.5)
            )

            denominator = frequency + k1 * (
                1 - b + b * length / max(average_length, 1)
            )

            term_score = idf * (
                frequency * (k1 + 1) / denominator
            )

            weight = CORE_TERM_WEIGHTS.get(term, 1.0)
            score += weight * query_frequency * term_score

        scores[chunk_id] = score

    return scores


def normalize_formula_text(text):
    text = unicodedata.normalize("NFKC", str(text).lower())

    # Use Unicode code points to avoid PowerShell encoding corruption.
    text = text.replace(chr(0x2212), "-")  # Minus
    text = text.replace(chr(0x00D7), "*")  # Multiplication
    text = text.replace(chr(0x00B7), "*")  # Middle dot

    return "".join(text.split())

def has_formula_evidence(text):
    normalized = normalize_formula_text(text)

    patterns = (
        "i2r",
        "v2/r",
        "p=i2r",
        "p=v2/r",
        "p=vi",
        "p=iv",
        "v=ir",
        "r=v/i",
        "i=v/r",
    )

    return any(pattern in normalized for pattern in patterns)


def detect_query_intent(query):
    q = query.lower().strip()

    comparison = any(term in q for term in (
        "difference between", "differences between",
        "compare", "comparison", "distinguish between", "versus"
    ))

    calculation = any(term in q for term in (
        "calculate", "compute", "solve", "find the value",
        "find", "determine", "numerical", "how much", "work out"
    ))

    explicit_formula = any(term in q for term in (
        "formula", "equation", "relationship",
        "relation between", "mathematical expression"
    ))

    power_using_voltage_current = (
        "power" in q
        and "voltage" in q
        and "current" in q
        and any(term in q for term in (
            "using", "calculate", "compute", "relationship",
            "relation", "formula", "find", "express"
        ))
    )

    power_relationship_query = (
        "power" in q
        and any(term in q for term in (
            "related to", "relate to",
            "depends on", "depend on",
            "relationship of", "relation of",
            "proportional to",
        ))
        and any(term in q for term in (
            "voltage", "current", "resistance",
        ))
    )

    power_using_voltage_resistance = (
        "power" in q
        and "voltage" in q
        and "resistance" in q
        and any(term in q for term in (
            "using", "calculate", "compute", "find",
            "determine", "formula", "equation",
        ))
    )

    formula = (
        explicit_formula
        or power_using_voltage_current
        or power_relationship_query
        or power_using_voltage_resistance
    )

    definition = (
        (
            q.startswith("what is")
            or q.startswith("who is")
            or "meaning of" in q
            or ("what does" in q and " mean" in q)
            or "define " in q
        )
        and not formula
    )

    explanation = any(term in q for term in (
        "what happens",
        "why does",
        "why is",
        "how does",
        "how do",
        "explain",
        "effect of",
        "increases and",
        "decreases and",
        "remains constant",
    ))

    derivation = any(term in q for term in (
        "derive",
        "derivation",
        "prove that",
        "show that",
        "deduce",
    ))

    diagram = any(term in q for term in (
        "diagram",
        "figure",
        "illustration",
        "circuit diagram",
        "draw",
    ))

    return {
        "comparison": comparison,
        "calculation": calculation,
        "formula": formula,
        "power": "power" in q,
        "definition": definition,
        "explanation": explanation,
        "derivation": derivation,
        "diagram": diagram,
    }

def classify_passage(text, features=None):
    lower = text.lower()
    formula_evidence = has_formula_evidence(text)
    features = features or {}

    # Chapter outlines are navigation material, not definitions.
    if "learning objectives" in lower or "table of contents" in lower:
        return "general"

    if (
        features.get("has_derivation_structure")
        or features.get("has_derivation_cue")
    ):
        return "derivation"

    conceptual_phrases = (
        "in other words", "this means",
        "provided r is kept constant",
        "directly proportional", "inversely proportional",
        "depends on", "characteristics are",
        "varies directly", "varies inversely",
        "in this case", "ratio v/i",
        "current is directly", "potential difference",
    )

    if (
        features.get("has_conceptual_relationship")
        or any(phrase in lower for phrase in conceptual_phrases)
    ):
        return "conceptual_explanation"

    formula_reference_phrases = (
        "wattage of a lamp is given by",
        "power is given by",
        "power can be expressed as",
        "electrical power is given by",
    )

    if formula_evidence and any(
        phrase in lower for phrase in formula_reference_phrases
    ):
        return "formula_reference"

    comparison_phrases = (
        "duality between series and parallel",
        "while comparing series and parallel",
        "whereas in a parallel circuit",
        "main characteristics of a series circuit",
        "main characteristics of a parallel circuit",
    )

    if any(phrase in lower for phrase in comparison_phrases):
        return "conceptual_explanation"

    has_solution = any(marker in lower for marker in (
        "solution.", "solution:", "sol.",
    ))

    if has_solution and (
        formula_evidence or features.get("has_formula")
    ):
        return "worked_example"

    if "example " in lower and has_solution:
        return "worked_example"

    exercise_phrases = (
        "tutorial problems", "exercise problems",
        "multiple choice questions",
        "answer the following questions",
        "review questions", "unsolved problems",
    )

    if any(phrase in lower for phrase in exercise_phrases):
        return "exercise"

    definition_phrases = (
        "is defined as", "may be defined as",
        "is known as", "is called",
        "can be stated as", "may be stated as",
        "is the ratio", "is a measure of",
        "law defines", "defines the relationship",
        "states that", "the practical unit of resistance is",
        "a conductor is said to have a resistance of one ohm",
        "resistance of a conductor measures the opposition",
        "resistance of a conductor measures opposition",
    )

    if any(phrase in lower for phrase in definition_phrases):
        return "definition"

    return "general"

def contextual_bonus(text, intent, features=None):
    lower = text.lower()
    features = features or {}
    passage_type = classify_passage(text, features)
    bonus = 0.0

    exercise_cues = (
        "tutorial problems", "exercise problems", "find the value",
        "determine the value", "calculate :", "which of the following",
        "(gate ", "(pune university", "(mumbai university",
        "(rgpv", "(v.t.u.",
    )

    exercise_like = (
        passage_type not in ("worked_example", "derivation", "formula_reference")
        and (
            passage_type == "exercise"
            or any(cue in lower for cue in exercise_cues)
        )
    )

    if intent.get("definition"):
        if "learning objectives" in lower:
            bonus -= 0.004
        elif passage_type == "definition":
            bonus += 0.0035
        elif passage_type == "conceptual_explanation":
            bonus += 0.001
        elif passage_type == "derivation" and features.get("has_derivation_structure"):
            bonus -= 0.0025

        if exercise_like:
            bonus -= 0.0015

    if intent.get("formula") and not intent.get("calculation"):
        if passage_type == "formula_reference":
            bonus += 0.006
        elif passage_type in ("derivation", "conceptual_explanation"):
            bonus += 0.001

        if has_formula_evidence(text):
            bonus += 0.0035
        if exercise_like:
            bonus -= 0.002

    if intent.get("comparison"):
        if passage_type == "conceptual_explanation":
            bonus += 0.002
        elif passage_type == "definition":
            bonus += 0.001

        if any(phrase in lower for phrase in (
            "whereas", "unlike", "in contrast", "compared with",
            "difference", "while comparing", "duality between",
            "series and parallel",
        )):
            bonus += 0.0015

        if exercise_like:
            bonus -= 0.001

    if intent.get("explanation"):
        if passage_type == "conceptual_explanation":
            bonus += 0.002

        if any(phrase in lower for phrase in (
            "directly proportional", "inversely proportional",
            "provided r is kept constant", "ratio v/i",
            "increases with", "decreases with",
        )):
            bonus += 0.003

        if exercise_like:
            bonus -= 0.0015

    if intent.get("calculation"):
        if passage_type == "worked_example":
            bonus += 0.004
            if intent.get("power") and has_power_formula_evidence(text):
                bonus += 0.002
        elif passage_type == "formula_reference":
            bonus -= 0.0015
        elif passage_type == "derivation":
            bonus += 0.0005

    if intent.get("derivation"):
        if passage_type == "derivation":
            bonus += 0.004
        elif passage_type in ("conceptual_explanation", "worked_example", "general"):
            bonus -= 0.0015

    return bonus

def has_power_formula_evidence(text):
    """
    Recognize explicitly introduced electrical-power formulas.
    Avoid treating every resistor calculation as a power formula reference.
    """
    lower = text.lower()
    compact = "".join(lower.split()).replace("?", "2")

    explicit_power_context = any(phrase in lower for phrase in (
        "electric power generated",
        "wattage of a lamp",
        "power is given by",
        "electrical power is given by",
    ))

    formula_evidence = "i2r" in compact and "v2/r" in compact

    return explicit_power_context and formula_evidence


def feature_aware_bonus(payload, intent):
    """
    Apply small structural relevance bonuses using stored Qdrant features.
    These signals supplement semantic and lexical retrieval.
    """
    features = payload.get("content_features") or {}
    bonus = 0.0

    passage_type = classify_passage(
        payload.get("text", ""),
        features,
    )

    if (
        intent.get("power")
        and intent.get("formula")
        and not intent.get("calculation")
        and has_power_formula_evidence(payload.get("text", ""))
    ):
        bonus += 0.008

    if intent.get("formula") and not intent.get("calculation"):
        if features.get("has_formula_definition"):
            bonus += 0.002
        if features.get("has_formula"):
            bonus += 0.0015
        if features.get("has_equation"):
            bonus += 0.001
        if features.get("has_formula_symbols"):
            bonus += 0.0005

    if intent.get("definition"):
        if features.get("has_definition_cue"):
            bonus += 0.002

    if intent.get("calculation"):
        if features.get("has_solution"):
            bonus += 0.0015
        if features.get("has_numerical_values"):
            bonus += 0.0005

    if intent.get("derivation"):
        if features.get("has_derivation_cue"):
            bonus += 0.003
        if features.get("has_derivation_structure"):
            bonus += 0.003
        if features.get("has_equation"):
            bonus += 0.0005

    if intent.get("diagram"):
        if features.get("has_diagram_reference"):
            bonus += 0.003

    if intent.get("explanation"):
        if features.get("has_definition_cue"):
            bonus += 0.0005
        if features.get("has_conceptual_relationship"):
            bonus += 0.002

    if intent.get("comparison"):
        if features.get("has_definition_cue"):
            bonus += 0.0008
        if features.get("has_conceptual_relationship"):
            bonus += 0.0015

    return bonus




def semantic_search(
    query: str,
    top_k: int = 5,
    resource_id: str | None = None
):
    query_vector = embed_query_text(query)

    conditions = []

    if resource_id:
        conditions.append(
            models.FieldCondition(
                key="resource_id",
                match=models.MatchValue(value=resource_id)
            )
        )

    query_filter = (
        models.Filter(must=conditions)
        if conditions else None
    )

    with qdrant_session() as client:
        if not client.collection_exists(COLLECTION):
            raise RuntimeError(
                "SAHA vector collection has not been created."
            )

        # Retrieve semantic candidates.
        dense_response = client.query_points(
            collection_name=COLLECTION,
            query=query_vector,
            query_filter=query_filter,
            limit=max(top_k * 10, 50),
            with_payload=True
        )

        dense_results = dense_response.points

        # Collect document payloads for BM25 before releasing Qdrant lock.
        documents = {}
        offset = None

        while True:
            records, next_offset = client.scroll(
                collection_name=COLLECTION,
                scroll_filter=query_filter,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False
            )

            for point in records:
                payload = point.payload

                if payload and payload.get("chunk_id"):
                    documents[payload["chunk_id"]] = payload

            if next_offset is None:
                break

            offset = next_offset

    dense_ranks = {
        point.payload["chunk_id"]: rank
        for rank, point in enumerate(dense_results, start=1)
        if point.payload and point.payload.get("chunk_id")
    }

    dense_scores = {
        point.payload["chunk_id"]: point.score
        for point in dense_results
        if point.payload and point.payload.get("chunk_id")
    }

    lexical_scores = bm25_scores(query, documents)
    intent = detect_query_intent(query)

    # Rank keyword candidates using BM25 and contextual evidence.
    lexical_candidates = []

    for chunk_id, score in lexical_scores.items():
        if score <= 0:
            continue

        lexical_candidates.append((chunk_id, score))

    lexical_candidates.sort(
        key=lambda item: item[1],
        reverse=True
    )

    lexical_ranks = {
        chunk_id: rank
        for rank, (chunk_id, _) in enumerate(
            lexical_candidates, start=1
        )
    }

    # Weighted Reciprocal Rank Fusion.
    rrf_constant = 60
    semantic_weight = 1.0
    keyword_weight = 1.15

    combined = {}
    candidate_ids = set(dense_ranks) | set(lexical_ranks)

    for chunk_id in candidate_ids:
        if chunk_id not in documents:
            continue

        dense_rank = dense_ranks.get(chunk_id)
        lexical_rank = lexical_ranks.get(chunk_id)

        hybrid_score = 0.0

        if dense_rank is not None:
            hybrid_score += (
                semantic_weight / (rrf_constant + dense_rank)
            )

        if lexical_rank is not None:
            hybrid_score += (
                keyword_weight / (rrf_constant + lexical_rank)
            )

        payload = documents[chunk_id]
        text = payload.get("text", "")

        hybrid_score += contextual_bonus(text, intent, payload.get('content_features'))

        feature_bonus = feature_aware_bonus(payload, intent)
        hybrid_score += feature_bonus

        combined[chunk_id] = {
            "hybrid_score": hybrid_score,
            "feature_bonus": feature_bonus,
            "semantic_score": dense_scores.get(chunk_id),
            "lexical_score": lexical_scores.get(chunk_id, 0.0),
            "payload": documents[chunk_id],
            "dense_rank": dense_rank,
            "lexical_rank": lexical_rank,
        }

    ranked = sorted(
        combined.items(),
        key=lambda item: item[1]["hybrid_score"],
        reverse=True
    )

    results = []

    for rank, (chunk_id, item) in enumerate(
        ranked[:top_k], start=1
    ):
        payload = item["payload"]
        sources = []

        if item["dense_rank"] is not None:
            sources.append("semantic")

        if item["lexical_rank"] is not None:
            sources.append("keyword")

        results.append({
            "rank": rank,
            "score": round(item["hybrid_score"], 6),
            "semantic_score": (
                round(item["semantic_score"], 4)
                if item["semantic_score"] is not None
                else None
            ),
            "lexical_score": round(item["lexical_score"], 4),
            "feature_bonus": round(item["feature_bonus"], 6),
            "retrieval_sources": sources,
            "resource_id": payload["resource_id"],
            "chunk_id": chunk_id,
            "page_number": payload["page_number"],
            "passage_type": classify_passage(payload["text"], payload.get("content_features")),
            "text": payload["text"],
            "unresolved_glyph_count": payload.get(
                "unresolved_glyph_count", 0
            ),
        })

    return results
