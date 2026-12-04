"""Thread-safe in-memory job registry with secure identifiers."""

from __future__ import annotations

import secrets
import threading
from collections import Counter
from typing import Optional

from src.core.jobs import Example, Job, JobStatus, LoraConfig, Tier, TrainConfig

TOKEN_BYTES = 32  # 256-bit bearer tokens
JOB_ID_BYTES = 16


def new_token() -> str:
    return secrets.token_urlsafe(TOKEN_BYTES)


def new_job_id() -> str:
    return "job_" + secrets.token_hex(JOB_ID_BYTES)


class JobRegistry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, Job] = {}
        self._seq = 0
        self._submitted_by_tier: Counter[str] = Counter()

    def create(
        self,
        *,
        client_job_id: str,
        tier: Tier,
        lora: LoraConfig,
        train: TrainConfig,
        examples: tuple[Example, ...],
        arrival: float,
        deadline: float,
        est_total_s: float,
        est_step_tokens: int = 0,
    ) -> Job:
        token = new_token()
        with self._lock:
            job_id = new_job_id()
            while job_id in self._jobs:  # astronomically unlikely
                job_id = new_job_id()
            self._seq += 1
            job = Job(
                job_id=job_id,
                token=token,
                client_job_id=client_job_id,
                tier=tier,
                lora=lora,
                train=train,
                examples=examples,
                arrival=arrival,
                deadline=deadline,
                est_total_s=est_total_s,
                seq=self._seq,
                est_step_tokens=est_step_tokens,
            )
            self._jobs[job_id] = job
            self._submitted_by_tier[tier.value] += 1
            return job

    def get(self, job_id: str) -> Optional[Job]:
        with self._lock:
            return self._jobs.get(job_id)

    def __len__(self) -> int:
        with self._lock:
            return len(self._jobs)

    def counters(self) -> dict[str, object]:
        """Aggregate, non-sensitive counters."""
        with self._lock:
            jobs = list(self._jobs.values())
            submitted = dict(self._submitted_by_tier)
        by_status: Counter[str] = Counter({s.value: 0 for s in JobStatus})
        by_tier_status: dict[str, Counter[str]] = {
            t.value: Counter({s.value: 0 for s in JobStatus}) for t in Tier
        }
        steps_done = 0
        preemptions = 0
        max_stall = 0.0
        for job in jobs:
            snap = job.snapshot()
            if snap.status is JobStatus.RUNNING:
                max_stall = max(max_stall, job.seconds_since_progress())
            by_status[snap.status.value] += 1
            by_tier_status[job.tier.value][snap.status.value] += 1
            steps_done += snap.done_steps
            preemptions += job.preemptions
        return {
            "jobs_total": len(jobs),
            "jobs_by_status": dict(by_status),
            "jobs_by_tier": {t: dict(c) for t, c in by_tier_status.items()},
            "submitted_by_tier": {t.value: submitted.get(t.value, 0) for t in Tier},
            "optimizer_steps_done": steps_done,
            "preemptions": preemptions,
            # Liveness: longest time any running job has gone without a reported step.
            "running_max_seconds_since_progress": round(max_stall, 3),
        }
