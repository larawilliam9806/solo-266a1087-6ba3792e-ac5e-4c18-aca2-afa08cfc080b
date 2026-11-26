"""Client-disconnect semantics for single and multi (instances) submissions.

A sampler that drops its connection while waiting must have its still-queued
sequences removed immediately (even if sibling sequences already entered the
running batch).  A batch that has started runs to completion and keeps the
exclusive inference slot; online batch-mates still get their scores.  Scores
produced for the disconnected request afterwards are not counted as
delivered, and a disconnect is never counted as a timeout.
"""
from __future__ import annotations

import http.client
import json
import threading
import time

import pytest

pytest.importorskip("httpx")
pytest.importorskip("uvicorn")
pytest.importorskip("fastapi")
pytest.importorskip("numpy")
pytest.importorskip("onnxruntime")

import httpx  # noqa: E402

from server_util import ServerHandle, make_settings  # noqa: E402


def open_post(port: int, payload: dict, path: str = "/score") -> http.client.HTTPConnection:
    """Send a full POST and return the still-open connection."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request(
        "POST",
        path,
        body=json.dumps(payload),
        headers={"Content-Type": "application/json"},
    )
    return conn


def wait_for(predicate, timeout_s: float = 5.0, interval: float = 0.01) -> bool:
    end = time.time() + timeout_s
    while time.time() < end:
        if predicate():
            return True
        time.sleep(interval)
    return False


def test_disconnect_while_queued_is_removed_immediately():
    settings = make_settings(batch_window_ms=500.0, max_elements=4096)
    with ServerHandle(settings) as s:
        stats = lambda: httpx.get(s.base_url + "/stats", timeout=2).json()  # noqa: E731

        conn = open_post(s.port, {"values": [0.1] * 11, "timeout_ms": 30000})
        assert wait_for(lambda: stats()["queue_depth"] == 1, 5.0)

        conn.close()  # sampler goes away while its sequence is queued

        # The queued sequence is dropped well before the 500ms batch window.
        assert wait_for(lambda: stats()["queue_depth"] == 0, 1.0)

        time.sleep(0.8)  # let the (now empty) batch window elapse
        st = stats()
        assert st["disconnected"] >= 1
        assert st["queue_depth"] == 0
        # Never inferred, never delivered, and not counted as a timeout.
        assert st["total_batches"] == 0
        assert st["scores_delivered"] == 0
        assert st["timeouts_queued"] == 0
        assert st["timeouts_running"] == 0
        assert all(11 not in b["lengths"] for b in st["recent_batches"])

        # Worker is still alive and serving online clients.
        r = httpx.post(
            s.base_url + "/score",
            json={"values": [1, 2, 3], "timeout_ms": 5000},
            timeout=5,
        )
        assert r.status_code == 200, r.text


def test_disconnect_inside_running_batch_completes_and_is_not_delivered():
    settings = make_settings(
        batch_window_ms=50.0, inference_delay_ms=600.0, max_elements=4096
    )
    with ServerHandle(settings) as s:
        stats = lambda: httpx.get(s.base_url + "/stats", timeout=2).json()  # noqa: E731
        online: dict = {}

        def online_request():
            online["resp"] = httpx.post(
                s.base_url + "/score",
                json={"values": [0.2] * 5, "timeout_ms": 8000},
                timeout=15,
            )

        t = threading.Thread(target=online_request)
        t.start()
        time.sleep(0.05)
        # Joins the same batch as the online request, then goes away
        # mid-inference.
        conn = open_post(s.port, {"values": [0.9] * 7, "timeout_ms": 8000})
        assert wait_for(lambda: stats()["active_batches"] == 1, 5.0)
        conn.close()

        t.join(timeout=20)

        # The online batch-mate still receives its score after the full
        # inference (~600ms): the started batch ran to completion.
        resp = online["resp"]
        assert resp.status_code == 200, resp.text
        assert isinstance(resp.json()["score"], float)

        st = stats()
        assert st["total_batches"] == 1
        last = st["last_batch"]
        assert last is not None and last["size"] == 2
        assert st["completed"] == 2
        # Only the online client's score counts as delivered.
        assert st["scores_delivered"] == 1
        # A disconnect is not a timeout.
        assert st["timeouts_queued"] == 0
        assert st["timeouts_running"] == 0
        assert last["expired_inside"] == 0
        assert st["disconnected"] >= 1
        assert st["peak_concurrent_batches"] == 1


def test_disconnect_multi_instances_drops_queued_siblings():
    # Budget 10 fits two length-4 rows per padded batch (2*4=8) but not
    # three (3*4=12): one instances request of three rows puts two rows in
    # the running batch while the third is still queued at disconnect time.
    settings = make_settings(
        batch_window_ms=50.0, inference_delay_ms=500.0, max_elements=10
    )
    with ServerHandle(settings) as s:
        stats = lambda: httpx.get(s.base_url + "/stats", timeout=2).json()  # noqa: E731

        conn = open_post(
            s.port,
            {"instances": [[0.1] * 4, [0.2] * 4, [0.3] * 4], "timeout_ms": 30000},
        )
        # Two siblings enter the running batch; the third stays queued.
        assert wait_for(lambda: stats()["active_batches"] == 1, 5.0)
        assert stats()["queue_depth"] == 1

        conn.close()  # sampler goes away mid-inference

        # The still-queued sibling is removed immediately, even though two
        # siblings are already inside the running batch ...
        assert wait_for(lambda: stats()["queue_depth"] == 0, 1.0)
        # ... while the started batch keeps the inference slot and runs on.
        assert stats()["active_batches"] == 1

        time.sleep(0.8)  # let the running batch finish
        st = stats()
        assert st["total_batches"] == 1  # the third row never ran
        last = st["last_batch"]
        assert last is not None and last["size"] == 2
        assert st["completed"] == 2
        # Nothing was delivered to the disconnected request ...
        assert st["scores_delivered"] == 0
        assert st["disconnected"] == 3  # 2 running marked + 1 queued dropped
        # ... and none of it counted as a timeout.
        assert st["timeouts_queued"] == 0
        assert st["timeouts_running"] == 0
        assert last["expired_inside"] == 0
        assert st["peak_concurrent_batches"] == 1

        # Service keeps working for online clients.
        r = httpx.post(
            s.base_url + "/score",
            json={"values": [1, 2, 3], "timeout_ms": 5000},
            timeout=5,
        )
        assert r.status_code == 200, r.text
