"""Deadline-ordered job queues (not thread-safe; guarded by the Scheduler)."""

from __future__ import annotations

import heapq
from typing import Optional

from src.core.jobs import Job


class DeadlineQueue:
    """Min-heap ordered by (deadline, arrival, seq): EDF with FIFO tie-break.

    For the batch tier deadline = arrival + const, so this is FIFO. A paused
    job keeps its original key and therefore its place in line.
    """

    def __init__(self) -> None:
        self._heap: list[tuple[float, float, int, Job]] = []
        self._ids: set[str] = set()

    def push(self, job: Job) -> None:
        if job.id in self._ids:
            raise ValueError(f"job already queued: {job.id}")
        heapq.heappush(self._heap, (job.deadline, job.arrival, job.seq, job))
        self._ids.add(job.id)

    def peek(self) -> Optional[Job]:
        return self._heap[0][3] if self._heap else None

    def pop(self) -> Job:
        job = heapq.heappop(self._heap)[3]
        self._ids.discard(job.id)
        return job

    def ordered(self) -> list[Job]:
        """All queued jobs in pop order (does not modify the queue)."""
        return [entry[3] for entry in sorted(self._heap, key=lambda e: e[:3])]

    def remove(self, job: Job) -> None:
        """Remove a specific queued job (admission may skip the head)."""
        if job.id not in self._ids:
            raise KeyError(job.id)
        self._heap = [e for e in self._heap if e[3].id != job.id]
        heapq.heapify(self._heap)
        self._ids.discard(job.id)

    def __len__(self) -> int:
        return len(self._heap)

    def __contains__(self, job: Job) -> bool:
        return job.id in self._ids
