from __future__ import annotations

from typing import Any


class ProvenanceResolutionError(KeyError):
    """A claim or README provenance pointer did not resolve."""


def _unescape(part: str) -> str:
    # JSON Pointer unescaping (RFC 6901). `~1` must be decoded before `~0`.
    return part.replace("~1", "/").replace("~0", "~")


def resolve_json_pointer(document: Any, pointer: str) -> Any:
    """Resolve a JSON Pointer through nested dictionaries and lists.

    This is deliberately strict: list segments must be non-negative decimal
    indices, dictionary segments must exist, and traversal through a scalar is
    an error. A provenance pointer must never be treated as documentation-only
    text.
    """
    if not isinstance(pointer, str) or not pointer.startswith("/"):
        raise ProvenanceResolutionError(f"not an absolute JSON Pointer: {pointer!r}")

    current = document
    for raw_part in pointer.split("/")[1:]:
        part = _unescape(raw_part)
        if isinstance(current, list):
            if not (part.isascii() and part.isdigit()):
                raise ProvenanceResolutionError(
                    f"list segment is not a non-negative index in {pointer!r}: {part!r}"
                )
            index = int(part)
            try:
                current = current[index]
            except IndexError as exc:
                raise ProvenanceResolutionError(
                    f"list index {index} out of range in {pointer!r}"
                ) from exc
        elif isinstance(current, dict):
            try:
                current = current[part]
            except KeyError as exc:
                raise ProvenanceResolutionError(
                    f"missing object key {part!r} in {pointer!r}"
                ) from exc
        else:
            raise ProvenanceResolutionError(
                f"cannot traverse scalar at {part!r} in {pointer!r}"
            )
    return current
