"""HTTP routes for the public API contract."""

from __future__ import annotations

import json
import time

from fastapi import APIRouter, Header, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import ValidationError

from src.api.auth import authorize_job
from src.api.schemas import JobCreateRequest, JobCreateResponse, JobStatusResponse
from src.core.jobs import JobStatus
from src.core.service import Services

router = APIRouter(prefix="/v1")


def _services(request: Request) -> Services:
    return request.app.state.services


def bad_request(detail: str, errors: list[dict] | None = None) -> JSONResponse:
    body: dict[str, object] = {"detail": detail}
    if errors:
        body["errors"] = errors
    return JSONResponse(status_code=400, content=body)


def summarize_validation_errors(exc: ValidationError) -> list[dict]:
    # Location and message only: never echo submitted values back.
    return [
        {"loc": [str(p) for p in err.get("loc", ())], "msg": str(err.get("msg", ""))}
        for err in exc.errors(include_url=False, include_input=False, include_context=False)
    ][:50]


@router.post("/jobs", response_model=JobCreateResponse)
async def create_job(request: Request):
    svc = _services(request)
    body = await request.body()
    if len(body) > svc.settings.max_request_bytes:
        return bad_request("request body too large")
    try:
        payload = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return bad_request("request body must be valid JSON")
    if not isinstance(payload, dict):
        return bad_request("request body must be a JSON object")
    try:
        req = JobCreateRequest.model_validate(payload)
    except ValidationError as exc:
        return bad_request("invalid job specification", summarize_validation_errors(exc))
    if len(req.examples) > svc.settings.max_examples:
        return bad_request(f"too many examples (max {svc.settings.max_examples})")

    if not svc.is_ready():
        return JSONResponse(status_code=503, content={"detail": "service not ready"})

    job = svc.submit(
        client_job_id=req.job_id,
        tier=req.tier,
        lora=req.lora.to_domain(),
        train=req.train.to_domain(),
        examples=tuple(r.to_domain() for r in req.examples),
    )
    return JobCreateResponse(job_id=job.id, token=job.token, tier=job.tier, deadline=job.deadline)


@router.get("/jobs/{job_id}", response_model=JobStatusResponse)
def get_job(job_id: str, request: Request, authorization: str | None = Header(default=None)):
    job = authorize_job(_services(request).registry, job_id, authorization)
    snap = job.snapshot()
    return JobStatusResponse(
        status=snap.status.value,
        done_steps=snap.done_steps,
        total_steps=snap.total_steps,
        loss=snap.loss,
        done_at=snap.done_at,
    )


@router.get("/jobs/{job_id}/adapter")
def get_adapter(job_id: str, request: Request, authorization: str | None = Header(default=None)):
    job = authorize_job(_services(request).registry, job_id, authorization)
    path = job.artifact_path  # non-None only when status is done
    if job.status is not JobStatus.DONE or path is None:
        return JSONResponse(status_code=409, content={"detail": "adapter not ready"})
    return FileResponse(path, media_type="application/x-tar", filename=f"{job.id}.tar")


@router.get("/stats")
def get_stats(request: Request):
    svc = _services(request)
    if not svc.is_ready():
        return JSONResponse(status_code=503, content={"ready": False, "engine": svc.engine.name})
    return {
        "ready": True,
        "engine": svc.engine.name,
        "profile": svc.settings.profile,
        "engine_mode": svc.settings.engine_mode,
        "workers": len(svc.pool.workers),
        "uptime_s": round(max(0.0, time.time() - svc.started_at), 3),
        **svc.registry.counters(),
        "scheduler": svc.scheduler.stats(),
        "engine_stats": svc.engine.stats(),
        "workers_stats": svc.pool.stats(),
        "estimator": {"seconds_per_token": svc.estimator.seconds_per_token()},
        "artifacts": svc.store.stats(),
        "config": svc.settings.public_config(),
    }
