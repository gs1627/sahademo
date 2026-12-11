from collections import Counter
from pathlib import Path
import re
import unicodedata

import pymupdf

from backend.services.storage_utils import atomic_write_json

RESOURCE_ID = "52db34dc-13bf-4966-a6e4-1926eceb3f64"

# Adobe Symbol mappings verified against the Unicode Consortium table.
# Applied to this inspected document only.
SYMBOL_MAP = {
    "\uf020": " ",
    "\uf02b": "+",
    "\uf02d": "−",
    "\uf02e": ".",
    "\uf02f": "/",
    "\uf030": "0",
    "\uf033": "3",
    "\uf034": "4",
    "\uf036": "6",
    "\uf039": "9",
    "\uf03d": "=",
    "\uf028": "(",
    "\uf029": ")",
    "\uf05c": "∴",
    "\uf061": "α",
    "\uf062": "β",
    "\uf068": "η",
    "\uf06d": "µ",
    "\uf06e": "ν",
    "\uf070": "π",
    "\uf072": "ρ",
    "\uf073": "σ",
    "\uf0a1": "ϒ",
    "\uf0a2": "′",
    "\uf0a3": "•",  # Specific to this PDF's chapter-outline font.
    "\uf0a4": "⁄",
    "\uf0a5": "∞",
    "\uf0a6": "ƒ",
    "\uf0ae": "→",
    "\uf0b1": "±",
    "\uf0b4": "×",
    "\uf0b5": "∝",
    "\uf0c4": "⊗",
    "\uf0d9": "∧",
}


def validate_pdf_file(pdf_path: Path) -> int:
    """Validate that pdf_path exists, is readable, unencrypted, and has pages."""
    if not pdf_path.is_file():
        raise FileNotFoundError("Original PDF not found.")

    if pdf_path.stat().st_size == 0:
        raise ValueError("Original PDF file is empty.")

    try:
        with pymupdf.open(pdf_path) as document:
            if document.needs_pass:
                raise ValueError("Encrypted or password-protected PDFs are not supported.")
            total_pages = len(document)
            if total_pages == 0:
                raise ValueError("PDF contains zero pages.")
            return total_pages
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Invalid or corrupted PDF file: {exc}") from exc


def normalize_pdf_text(text: str, resource_id: str) -> str:
    """Normalize extracted PDF text and apply verified symbol mappings when applicable."""
    cleaned = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")

    if resource_id == RESOURCE_ID:
        return cleaned.translate(
            {ord(source): target for source, target in SYMBOL_MAP.items()}
        )

    cleaned = unicodedata.normalize("NFC", cleaned)
    cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def get_private_use_counts(text: str) -> Counter:
    return Counter(
        f"U+{ord(char):04X}"
        for char in text
        if unicodedata.category(char) == "Co"
    )


def extract_pdf_text(pdf_path: Path, output_path: Path, resource_id: str) -> dict:
    """Validate, extract, and normalize text from a PDF into a processed JSON file."""
    validate_pdf_file(pdf_path)

    pages = []

    try:
        with pymupdf.open(pdf_path) as document:
            total_pages = len(document)

            for index, page in enumerate(document):
                raw_text = page.get_text("text").strip()

                normalized_text = normalize_pdf_text(
                    raw_text,
                    resource_id,
                )

                pages.append({
                    "page_number": index + 1,
                    "text": raw_text,
                    "normalized_text": normalized_text,
                    "has_text": bool(raw_text),
                    "has_normalized_text": bool(normalized_text),
                })
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Failed to read PDF contents: {exc}") from exc

    all_raw_text = "\n".join(p["text"] for p in pages)
    all_normalized_text = "\n".join(p["normalized_text"] for p in pages)

    if resource_id == RESOURCE_ID:
        mapped_counts = Counter(
            f"U+{ord(char):04X}"
            for char in all_raw_text
            if char in SYMBOL_MAP
        )
        normalization_method = "verified_symbol_mapping_v2"
    else:
        mapped_counts = Counter()
        normalization_method = "general_text_normalization_v1"

    # Correctly count only characters still unresolved after normalization.
    unresolved_counts = get_private_use_counts(all_normalized_text)

    result = {
        "resource_id": resource_id,
        "total_pages": total_pages,
        "extraction_method": "pymupdf",
        "normalization_method": normalization_method,
        "normalization_summary": {
            "mapped_character_counts": dict(mapped_counts),
            "unresolved_private_use_characters": dict(unresolved_counts),
        },
        "pages": pages,
    }

    atomic_write_json(output_path, result, indent=2)

    return {
        "resource_id": resource_id,
        "total_pages": total_pages,
        "pages_with_text": sum(1 for p in pages if p["has_text"]),
        "pages_without_text": sum(1 for p in pages if not p["has_text"]),
        "mapped_characters": sum(mapped_counts.values()),
        "unresolved_private_use_characters": dict(unresolved_counts),
        "normalization_method": normalization_method,
        "output_file": str(output_path),
    }
