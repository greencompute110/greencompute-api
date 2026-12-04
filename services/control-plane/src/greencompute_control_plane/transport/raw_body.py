"""The exact bytes a miner sent, for checking its signature.

Every route that verifies a miner's signature over a request body takes
`raw_body: RawBody` and passes it to require_miner_request. Never verify over a
re-serialised model: a field added to a protocol model makes the control
plane's re-serialisation differ from what nodes on an older protocol signed,
and their valid reports would be refused.

Shared by the control plane and the validator. As a dependency, a route
stays a plain `def` and keeps running in the threadpool.
"""
from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Request


async def _raw_body(request: Request) -> bytes:
    return await request.body()


RawBody = Annotated[bytes, Depends(_raw_body)]
