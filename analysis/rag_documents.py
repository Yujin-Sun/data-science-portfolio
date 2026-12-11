"""Prepare PDF page text and source metadata without contacting external services."""

from collections.abc import Mapping
import math
import re


def clean_text(text):
    if not isinstance(text, str):
        raise TypeError("Page text must be a string")
    return re.sub(r"\x00+", " ", text).replace("\r\n", "\n").replace("\r", "\n")


def clean_metadata(value):
    if isinstance(value, str):
        return clean_text(value)
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("Metadata keys must be strings")
        cleaned = {}
        for key, item in value.items():
            key = clean_text(key)
            if key in cleaned:
                raise ValueError("Metadata keys collide after cleaning")
            cleaned[key] = clean_metadata(item)
        return cleaned
    if isinstance(value, (list, tuple)):
        return [clean_metadata(item) for item in value]
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    raise TypeError("Metadata must contain finite JSON-compatible values")


def sanitize_page(page_content, metadata=None):
    text = clean_text(page_content)
    if not text.strip():
        return None
    if metadata is not None and not isinstance(metadata, Mapping):
        raise TypeError("Page metadata must be a mapping")
    return {"page_content": text, "metadata": clean_metadata(metadata or {})}


def format_context(records):
    blocks = []
    for index, record in enumerate(records, 1):
        metadata = record["metadata"]
        page = metadata.get("page")
        page_label = str(page + 1) if type(page) is int and page >= 0 else "unknown"
        blocks.append(
            f"[{index}] {record['page_content']}\n"
            f"Source: {metadata.get('source', 'unknown')}; page: {page_label}"
        )
    return "\n\n".join(blocks)
