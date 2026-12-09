"""QuantServe: Plug-and-play LLM Shadow Proxy, Replay Diff UI & Agent-Ready Migration Engine."""
from __future__ import annotations

from typing import Any

__version__ = "2.0.0"
__all__ = ["__version__", "shadow_client"]


def shadow_client(*args: Any, **kwargs: Any) -> Any:
    """Wrap an OpenAI-compatible client in 1 line for background shadow mirroring."""
    from quantserve.shadow.sdk import shadow

    return shadow(*args, **kwargs)
