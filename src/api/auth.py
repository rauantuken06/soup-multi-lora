"""Bearer-token authorization for per-job endpoints.

Every failure mode (unknown job, missing header, malformed header, wrong
token, another job's token) yields the *same* 404 response, so callers cannot
learn whether a job exists. Tokens are compared in constant time, and an
unknown job is compared against a dummy token to keep timing uniform.
"""

from __future__ import annotations

import hmac
from typing import Optional

from fastapi import HTTPException, status

from src.core.jobs import Job
from src.core.registry import JobRegistry, new_token

NOT_FOUND_DETAIL = "Not Found"
_DUMMY_TOKEN = new_token()


def not_found() -> HTTPException:
    return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=NOT_FOUND_DETAIL)


def extract_bearer(authorization: Optional[str]) -> Optional[str]:
    if not authorization:
        return None
    scheme, _, token = authorization.strip().partition(" ")
    token = token.strip()
    if scheme.lower() != "bearer" or not token:
        return None
    return token


def authorize_job(registry: JobRegistry, job_id: str, authorization: Optional[str]) -> Job:
    presented = extract_bearer(authorization) or ""
    job = registry.get(job_id)
    expected = job.token if job is not None else _DUMMY_TOKEN
    ok = hmac.compare_digest(presented.encode("utf-8"), expected.encode("utf-8"))
    if job is None or not presented or not ok:
        raise not_found()
    return job
