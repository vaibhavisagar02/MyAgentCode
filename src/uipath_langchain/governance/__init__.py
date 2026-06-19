"""Governance integration for ``uipath-langchain``.

Registers :class:`LangChainAdapter` with the global adapter registry in
``uipath.core.adapters`` so ``uipath.runtime.governance.GovernanceRuntime``
can attach the LangChain-specific inner hooks (BEFORE_MODEL,
AFTER_MODEL, TOOL_CALL, AFTER_TOOL) when it sees a LangChain or
LangGraph agent.

Registration is **idempotent**: calling :func:`register_governance_adapter`
twice is a no-op on the second call.

Wiring:
    1. Importing this module triggers registration as a side-effect, so
       any caller that does ``import uipath_langchain.governance`` is
       opted in.
    2. The package also exposes :func:`register_governance_adapter` as an
       entry point under ``uipath.governance.adapters`` so an upstream
       discoverer (or ``uipath-core`` if/when it grows entry-point
       discovery) can plug us in without an explicit import.
"""

from __future__ import annotations

import logging

from uipath.core.adapters import get_adapter_registry

from .adapter import (
    GovernanceCallbackHandler,
    GovernedLangChainAgent,
    LangChainAdapter,
)

logger = logging.getLogger(__name__)


def register_governance_adapter() -> None:
    """Register :class:`LangChainAdapter` with the global registry.

    Idempotent — safe to call multiple times.
    """
    registry = get_adapter_registry()
    if any(a.name == "LangChain" for a in registry.get_all()):
        return
    registry.register(LangChainAdapter())
    logger.debug("Registered uipath-langchain governance adapter")


# Side-effect registration on module import.
register_governance_adapter()


__all__ = [
    "GovernanceCallbackHandler",
    "GovernedLangChainAgent",
    "LangChainAdapter",
    "register_governance_adapter",
]
