"""Deterministic unit tests for the packing algorithm."""
from __future__ import annotations

import asyncio
from dataclasses import replace

import pytest

pytest.importorskip("numpy")

import numpy as np  # noqa: E402

from app.batcher import Batcher, Entry  # noqa: E402
from app.config import get_settings  # noqa: E402


def make_entry(batcher: Batcher, length: int, *, deadline_s: float = 10.0) -> Entry:
    loop = asyncio.get_event_loop()
    return Entry(
        id=f"e{length}",
        values=np.zeros(length, dtype=np.float32),
        length=length,
        timeout_ms=5000,
        deadline=loop.time() + deadline_s,
        future=loop.create_future(),
        created_at=loop.time(),
    )


def pack_once(policy: str, lengths: list[int], budget: int = 10):
    async def scenario():
        settings = replace(get_settings(), pack_policy=policy, max_elements=budget)
        b = Batcher(settings, engine=None)  # type: ignore[arg-type]
        for n in lengths:
            b._queue.append(make_entry(b, n))
        batch = b._pack()
        return [e.length for e in batch], [e.length for e in b._queue]

    return asyncio.run(scenario())


def test_skip_policy_keeps_trying():
    packed, left = pack_once("skip", [4, 8, 2])
    assert packed == [4, 2]
    assert left == [8]


def test_prefix_policy_stops_at_first_nonfit():
    packed, left = pack_once("prefix", [4, 8, 2])
    assert packed == [4]
    assert left == [8, 2]


def test_skip_all_fit():
    packed, left = pack_once("skip", [1, 2, 3], budget=20)
    assert packed == [1, 2, 3]
    assert left == []


def test_padded_budget_boundary():
    # 2 * 5 == 10 fits exactly; third would be 15 > 10.
    packed, left = pack_once("skip", [5, 5, 1], budget=10)
    assert packed == [5, 5]
    assert left == [1]


def test_expired_entries_are_dropped():
    async def scenario():
        settings = replace(get_settings(), pack_policy="skip", max_elements=100)
        b = Batcher(settings, engine=None)  # type: ignore[arg-type]
        good = make_entry(b, 3, deadline_s=10)
        stale = make_entry(b, 4, deadline_s=-1)
        b._queue.extend([good, stale])
        batch = b._pack()
        return [e.length for e in batch], [e.length for e in b._queue], b.timeouts_queued

    packed, left, timeouts = asyncio.run(scenario())
    assert packed == [3]
    assert left == []
    assert timeouts == 1


def test_sum_budget_mode():
    async def scenario():
        settings = replace(
            get_settings(), budget_mode="sum", max_elements=10, pack_policy="prefix"
        )
        b = Batcher(settings, engine=None)  # type: ignore[arg-type]
        for n in (6, 3, 2):  # 6+3=9 fits, +2=11 no
            b._queue.append(make_entry(b, n))
        batch = b._pack()
        return [e.length for e in batch], [e.length for e in b._queue]

    packed, left = asyncio.run(scenario())
    assert packed == [6, 3]
    assert left == [2]


def test_disconnect_removes_queued_entry_without_timeout():
    async def scenario():
        settings = replace(get_settings(), pack_policy="skip", max_elements=100)
        b = Batcher(settings, engine=None)  # type: ignore[arg-type]
        gone = make_entry(b, 3)
        alive = make_entry(b, 4)
        b._queue.extend([gone, alive])
        b.handle_disconnect([gone])
        assert gone.state == "cancelled"
        assert gone.client_alive is False
        assert gone.future.cancelled()
        assert list(b._queue) == [alive]
        # A disconnect is not a timeout.
        assert b.disconnected == 1
        assert b.timeouts_queued == 0
        batch = b._pack()
        return [e.length for e in batch], b.timeouts_queued

    packed, timeouts = asyncio.run(scenario())
    assert packed == [4]
    assert timeouts == 0


def test_disconnect_marks_running_entry_but_batch_continues():
    async def scenario():
        settings = replace(get_settings())
        b = Batcher(settings, engine=None)  # type: ignore[arg-type]
        entry = make_entry(b, 3)
        entry.state = "running"
        b.handle_disconnect([entry])
        # Still running: the started batch runs to completion ...
        assert entry.state == "running"
        # ... but it is marked so the score is not counted as delivered,
        # and the disconnect is not counted as a timeout.
        assert entry.client_alive is False
        assert b.disconnected == 1
        assert b.timeouts_running == 0

    asyncio.run(scenario())


def test_disconnect_after_timeout_does_not_double_count():
    async def scenario():
        settings = replace(get_settings())
        b = Batcher(settings, engine=None)  # type: ignore[arg-type]
        entry = make_entry(b, 3)
        b._queue.append(entry)
        b._handle_client_timeout(entry)  # deadline wins first
        assert b.timeouts_queued == 1
        b.handle_disconnect([entry])  # late disconnect notification
        assert b.timeouts_queued == 1  # unchanged
        assert b.disconnected == 0  # already gone: nothing left to drop

    asyncio.run(scenario())
