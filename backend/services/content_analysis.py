from __future__ import annotations

import re
import unicodedata

UNRESOLVED_MARKER = "[UNRESOLVED_MATH_GLYPH]"
CONTENT_ANALYSIS_VERSION = "1.2"

def normalize_text(text: str) -> str:
    """Normalize text for structural analysis without changing source text."""
    text = unicodedata.normalize("NFKC", str(text))
    return re.sub(r"\s+", " ", text).strip()

def detect_formula_features(text: str) -> dict:
    """Detect mathematical structures while avoiding ordinary punctuation."""

    normalized = normalize_text(text)

    patterns = {
        "has_equation": r"(?<![<>!])=(?!=)",
        "has_fraction": r"\b[A-Za-z0-9]+\s*/\s*[A-Za-z0-9]+\b",
        "has_exponent": r"\b[A-Za-z0-9]+\s*(?:\^|\u00b2|\u00b3)\s*[A-Za-z0-9]*",
        "has_math_operator": r"[×÷±√∑∫≈≠≤≥]",
        "has_formula_symbols": r"[=+\-*/]",
    }

    features = {
        name: bool(re.search(pattern, normalized))
        for name, pattern in patterns.items()
    }

    # Do not treat ordinary +, -, *, / punctuation alone as proof of a formula.
    features["has_formula"] = any(
        features[name]
        for name in (
            "has_equation",
            "has_fraction",
            "has_exponent",
            "has_math_operator",
        )
    )

    return features

def detect_content_features(text: str, unresolved_glyph_count: int = 0) -> dict:
    """Extract reusable structural features from an educational passage."""

    normalized = normalize_text(text)
    lower = normalized.lower()

    formula_features = detect_formula_features(normalized)

    has_solution = bool(re.search(
        r"\bsolution\s*[:.]|\bsol\.\s*",
        lower
    ))

    has_numerical_values = bool(re.search(
        r"\b\d+(?:\.\d+)?\s*(?:%|°|[a-zA-ZΩμ]+)?\b",
        normalized
    ))

    has_diagram_reference = bool(re.search(
        r"\b(?:fig(?:ure)?\.?\s*\d+|diagram|shown in the figure|as shown below)\b",
        lower
    ))

    has_definition_cue = any(phrase in lower for phrase in (
        "is defined as",
        "may be defined as",
        "is known as",
        "is called",
        "is the ratio",
        "is a measure of",
        "can be defined as",
    ))

    has_derivation_cue = any(phrase in lower for phrase in (
        "derive the expression",
        "derive an expression",
        "derivation of",
        "prove that",
        "proof of",
        "proof:",
        "to derive",
        "show that",
        "it can be derived",
    ))

    derivation_structure_cues = (
        r"\bfrom\s+(?:eq\.?|equation)\s*\(?[ivx\d]+\)?",
        r"\bsubstitut(?:e|ing|ed)\b",
        r"\brearrang(?:e|ing|ed)\b",
        r"\bsimplif(?:y|ied|ying|ication)\b",
        r"\busing\s+(?:the\s+)?(?:binomial|similar\s+triangles|elimination)\b",
        r"\bneglect(?:ing|ed)\b",
        r"\bexpand(?:ing|ed|sion)\b",
        r"\bwe\s+(?:get|obtain|have)\b",
    )

    derivation_structure_count = sum(
        bool(re.search(pattern, lower))
        for pattern in derivation_structure_cues
    )

    has_derivation_structure = (
        bool(formula_features.get("has_equation"))
        and derivation_structure_count >= 2
    )

    conceptual_relationship_cues = (
        r"\bdirectly\s+proportional\b",
        r"\binversely\s+proportional\b",
        r"\bvaries\s+directly\b",
        r"\bvaries\s+inversely\b",
        r"\bincreases?\s+with\b",
        r"\bdecreases?\s+with\b",
        r"\bprovided\s+.{0,60}\bconstant\b",
        r"\bremains?\s+constant\b",
        r"\bthe\s+more\b.{0,80}\bthe\s+more\b",
    )

    has_conceptual_relationship = any(
        re.search(pattern, lower)
        for pattern in conceptual_relationship_cues
    )

    has_formula_definition = any(phrase in lower for phrase in (
        "formula is",
        "is given by",
        "is expressed as",
        "is represented by",
        "the relation is",
        "the equation is",
        "can be written as",
    ))

    has_exercise_cue = any(phrase in lower for phrase in (
        "tutorial problems",
        "exercise problems",
        "multiple choice questions",
        "answer the following questions",
        "review questions",
        "unsolved problems",
    ))

    return {
        **formula_features,
        "has_numerical_values": has_numerical_values,
        "has_solution": has_solution,
        "has_diagram_reference": has_diagram_reference,
        "has_definition_cue": has_definition_cue,
        "has_formula_definition": has_formula_definition,
        "has_derivation_cue": has_derivation_cue,
        "has_derivation_structure": has_derivation_structure,
        "has_conceptual_relationship": has_conceptual_relationship,
        "has_exercise_cue": has_exercise_cue,
        "has_unresolved_glyphs": unresolved_glyph_count > 0,
        "unresolved_glyph_count": unresolved_glyph_count,
    }

def analyze_chunk(chunk: dict) -> dict:
    """Return content features without modifying the original chunk."""

    return detect_content_features(
        text=chunk.get("text", ""),
        unresolved_glyph_count=chunk.get("unresolved_glyph_count", 0),
    )
