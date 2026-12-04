"""Test-only HTTP job driver that respects the API contract.

The service generates its own ``job_id``. The ``job_id`` a client sends is only
a correlation key on the client side. Every status poll and adapter download
must therefore use the ``job_id`` returned by ``POST /v1/jobs``, together with
its token. This driver keeps both: results are keyed by the client ID for
convenience, and requests always go to the server ID.

Every response's HTTP status is checked before any field is read, so a broken
request fails at once with a useful message instead of polling forever.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

from tests.helpers import auth

TERMINAL = ("done", "failed")


@dataclass
class Submitted:
    key: str            # client-side correlation key (the client's job_id)
    job_id: str         # server-generated id: the only id used in requests
    token: str
    t_submit: float


def _short(body: object) -> str:
    text = body if isinstance(body, str) else repr(body)
    return text[:300]


def submit_job(client, body: dict, now: Callable[[], float] = time.time) -> Submitted:
    r = client.post("/v1/jobs", json=body)
    if r.status_code != 200:
        raise AssertionError(f"POST /v1/jobs for {body.get('job_id')!r} returned {r.status_code}: {_short(r.text)}")
    data = r.json()
    for field in ("job_id", "token"):
        if not isinstance(data.get(field), str) or not data[field]:
            raise AssertionError(f"POST /v1/jobs response lacks {field!r}: keys={sorted(data)}")
    return Submitted(key=body["job_id"], job_id=data["job_id"], token=data["token"], t_submit=now())


def get_status(client, sub: Submitted) -> dict:
    r = client.get(f"/v1/jobs/{sub.job_id}", headers=auth(sub.token))
    if r.status_code != 200:
        raise AssertionError(f"GET status of {sub.key!r} (server id {sub.job_id}) returned {r.status_code}")
    data = r.json()
    if "status" not in data:
        raise AssertionError(f"status response for {sub.key!r} lacks 'status': keys={sorted(data)}")
    return data


def download_adapter(client, sub: Submitted) -> bytes:
    r = client.get(f"/v1/jobs/{sub.job_id}/adapter", headers=auth(sub.token))
    if r.status_code != 200:
        raise AssertionError(f"GET adapter of {sub.key!r} (server id {sub.job_id}) returned {r.status_code}")
    return r.content


def drive_jobs(
    client,
    plan: Sequence[tuple[float, dict]],
    timeout_s: float,
    poll_s: float = 0.05,
    log: Optional[Callable[[str], None]] = None,
    now: Callable[[], float] = time.time,
) -> tuple[dict[str, Submitted], dict[str, dict]]:
    """Submit each ``(offset_s, body)`` at its offset; poll until every job is terminal.

    Returns ``(submitted, status)``, both keyed by the client ``job_id``. Each
    status gains ``service_s`` (submit to observed terminal state). Raises on
    timeout and names the jobs that are still pending.
    """
    keys = [b["job_id"] for _, b in plan]
    if len(set(keys)) != len(keys):
        raise ValueError("client job_ids must be unique within one plan (they are the local correlation keys)")
    pending = sorted(plan, key=lambda p: p[0])
    sub: dict[str, Submitted] = {}
    status: dict[str, dict] = {}
    last: dict[str, str] = {}
    t0 = now()
    while len(status) < len(plan):
        if now() - t0 > timeout_s:
            raise AssertionError(f"timeout after {timeout_s}s; pending={sorted(set(keys) - set(status))} "
                                 f"last={dict(sorted(last.items()))}")
        while pending and now() - t0 >= pending[0][0]:
            _, body = pending.pop(0)
            s = submit_job(client, body, now)
            sub[s.key] = s
            if log:
                log(f"submitted {s.key} ({len(sub)}/{len(plan)})")
        for key, s in sub.items():
            if key in status:
                continue
            st = get_status(client, s)
            last[key] = st["status"]
            if st["status"] in TERMINAL:
                status[key] = {**st, "service_s": round(now() - s.t_submit, 3)}
                if log:
                    log(f"{key}: {st['status']} {st.get('done_steps')}/{st.get('total_steps')} "
                        f"({len(status)}/{len(plan)} finished)")
        if len(status) < len(plan):
            time.sleep(poll_s)
    return sub, status
