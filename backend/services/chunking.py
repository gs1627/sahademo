from collections import Counter

from backend.services.content_analysis import (
    CONTENT_ANALYSIS_VERSION,
    analyze_chunk,
)


UNRESOLVED_GLYPH = "\uf09b"
UNRESOLVED_MARKER = "[UNRESOLVED_MATH_GLYPH]"


def split_page_text(text: str, max_chars: int = 1000, overlap: int = 150):
    """Split one page into overlapping chunks without crossing page boundaries."""

    chunks = []
    start = 0

    while start < len(text):
        hard_end = min(start + max_chars, len(text))
        end = hard_end

        if hard_end < len(text):
            lower_bound = start + int(max_chars * 0.60)
            newline = text.rfind("\n", lower_bound, hard_end)

            if newline > start:
                end = newline
            else:
                candidates = [
                    text.rfind(mark, lower_bound, hard_end)
                    for mark in [". ", "? ", "! ", "; "]
                ]

                sentence_boundary = max(candidates)

                if sentence_boundary >= lower_bound:
                    end = sentence_boundary + 1
                else:
                    space = text.rfind(" ", lower_bound, hard_end)

                    if space > start:
                        end = space

        segment = text[start:end]

        leading = len(segment) - len(segment.lstrip())
        trailing = len(segment.rstrip())

        actual_start = start + leading
        actual_end = start + trailing

        chunk_text = text[actual_start:actual_end]

        if chunk_text:
            chunks.append({
                "start_char": actual_start,
                "end_char": actual_end,
                "text": chunk_text
            })

        if end >= len(text):
            break

        next_start = max(start + 1, end - overlap)

        while next_start < len(text) and not text[next_start].isspace():
            next_start += 1

        while next_start < len(text) and text[next_start].isspace():
            next_start += 1

        if next_start <= start:
            next_start = end

        start = next_start

    return chunks


def chunk_document(document_data: dict, max_chars: int = 1000, overlap: int = 150):
    """Create page-aware chunks with reusable structural content features."""

    resource_id = document_data["resource_id"]
    pages = document_data.get("pages", [])

    if max_chars < 200:
        raise ValueError("Chunk size must be at least 200 characters.")

    if overlap < 0 or overlap >= max_chars:
        raise ValueError("Overlap must be non-negative and smaller than chunk size.")

    output_chunks = []
    chunks_by_page = Counter()

    for page in pages:
        page_number = page["page_number"]
        text = page.get("normalized_text") or page.get("text") or ""

        if not text.strip():
            continue

        page_chunks = split_page_text(
            text,
            max_chars=max_chars,
            overlap=overlap
        )

        for page_chunk_index, item in enumerate(page_chunks, start=1):
            chunk_text = item["text"]

            search_text = chunk_text.replace(
                UNRESOLVED_GLYPH,
                UNRESOLVED_MARKER
            )

            chunk = {
                "chunk_id": (
                    f"{resource_id}-p{page_number}-c{page_chunk_index}"
                ),
                "chunk_index": len(output_chunks) + 1,
                "page_number": page_number,
                "page_chunk_index": page_chunk_index,
                "start_char": item["start_char"],
                "end_char": item["end_char"],
                "text": chunk_text,
                "search_text": search_text,
                "unresolved_glyph_count": chunk_text.count(
                    UNRESOLVED_GLYPH
                )
            }

            chunk["content_features"] = analyze_chunk(chunk)

            output_chunks.append(chunk)
            chunks_by_page[page_number] += 1

    return {
        "resource_id": resource_id,
        "total_pages": len(pages),
        "total_chunks": len(output_chunks),
        "chunking_method": "page_aware_character_window_v1",
        "chunk_size": max_chars,
        "overlap": overlap,
        "unresolved_glyph_marker": UNRESOLVED_MARKER,
        "content_analysis_version": CONTENT_ANALYSIS_VERSION,
        "chunks_by_page": dict(chunks_by_page),
        "chunks": output_chunks
    }
