"""Helpers for the separate, byte-level local summarization model."""

SOURCE_PREFIX = "Source:\n"
SUMMARY_PREFIX = "\nSummary:\n"
MAX_SUMMARY_BYTES = 64


def build_summary_prefix(source: str) -> bytes:
    if not isinstance(source, str):
        raise TypeError("source must be text.")
    if not source:
        raise ValueError("source must not be empty.")
    source_bytes = source.encode("utf-8")
    prefix = SOURCE_PREFIX.encode("utf-8")
    suffix = SUMMARY_PREFIX.encode("utf-8")
    if not 0 < len(source_bytes) <= 65536:
        raise ValueError("source must contain between 1 and 65536 UTF-8 bytes.")
    return prefix + source_bytes + suffix


def truncate_utf8_bytes(text: str, maximum: int) -> str:
    if type(maximum) is not int or maximum < 1:
        raise ValueError("maximum must be a positive integer.")
    return text.encode("utf-8")[:maximum].decode("utf-8", errors="ignore")
