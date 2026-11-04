"""Load a record into an Inspect Scout transcript database. Each record supplies its transcripts
(``shortcut-scan scout import RECORD``); this inserts them."""

import asyncio
from collections.abc import AsyncIterator

from .._readers import require


def insert(db: str, transcripts: AsyncIterator) -> int:
    """Insert the transcripts into the database directory ``db``; return how many."""
    scout = require("inspect_scout", "scout")
    n = 0

    async def counted():
        nonlocal n
        async for t in transcripts:
            n += 1
            yield t

    async def run():
        async with scout.transcripts_db(db) as tdb:
            await tdb.insert(counted())

    asyncio.run(run())
    return n
