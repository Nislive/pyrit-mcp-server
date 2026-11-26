"""One-time PyRIT initialization for this process."""

from __future__ import annotations

import asyncio

_initialized = False
_lock = asyncio.Lock()


async def ensure_memory() -> None:
    """Initialize PyRIT with in-memory SQLite and the core attack techniques (idempotent)."""
    global _initialized
    if _initialized:
        return
    async with _lock:
        if _initialized:
            return

        from pyrit.setup import IN_MEMORY, initialize_pyrit_async
        from pyrit.setup.initializers.techniques import TechniqueInitializer

        # silent=True: PyRIT would otherwise print to stdout, which carries the MCP protocol.
        # env_files=[]: credentials come from create_target or the process environment only.
        await initialize_pyrit_async(
            IN_MEMORY,
            initializers=[TechniqueInitializer()],
            env_files=[],
            silent=True,
        )
        _initialized = True
