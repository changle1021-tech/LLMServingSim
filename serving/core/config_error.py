"""Structured configuration error carrying a JSON Pointer path.

Subclasses ``ValueError`` so existing callers catching ``ValueError`` remain
100% backwards-compatible while tooling (such as ``webui``) can highlight the
exact offending field.
"""

from __future__ import annotations


class ConfigError(ValueError):
    """Configuration validation error with an optional JSON Pointer ``path``."""

    def __init__(self, msg: str, path: str = "/cluster"):
        super().__init__(msg)
        self.msg = msg
        self.path = path
