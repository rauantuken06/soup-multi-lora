"""Artifact store: publishes validated adapter archives and reports storage health.

One store per service, shared by all workers (thread-safe). It owns the
artifact and staging directories under ``Settings.data_dir``:

* ``publish(staging_dir, job_id)`` validates and atomically writes the job's
  archive (``export.package_adapter``) and counts the outcome by reason;
* ``discard(job_id)`` removes a job's archive and staging directory (failure path);
* ``prepare()`` creates the directories and removes what a previous process left:
  temporaries, and archives/staging directories of jobs it owned (job state lives only
  in memory, so those files can never be downloaded again; they would only fill the disk);
* ``stats()`` reports aggregate counters and free space only (no paths, no ids).

Failures are classified (``export.failure_reason``): a full disk becomes
``InsufficientStorage``, so the job fails promptly with an actionable reason
instead of publishing a damaged archive or staying ``running``.
"""

from __future__ import annotations

import logging
import shutil
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Callable

from src.adapters.export import check_free_space, failure_reason, package_adapter, remove_stale_temporaries

log = logging.getLogger(__name__)


class ArtifactStore:
    def __init__(
        self,
        artifacts_dir: Path,
        staging_dir: Path,
        reserve_bytes: int = 0,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.staging_root = Path(staging_dir)
        self.reserve_bytes = reserve_bytes
        self._clock = clock
        self._lock = threading.Lock()
        self._published = 0
        self._bytes = 0
        self._seconds = 0.0
        self._max_seconds = 0.0
        self._failures: Counter[str] = Counter()
        self.stale_removed = 0
        self.orphans_removed = 0

    # ------------------------------------------------------------- layout
    def staging_dir(self, job_id: str) -> Path:
        return self.staging_root / job_id

    def artifact_path(self, job_id: str) -> Path:
        return self.artifacts_dir / f"{job_id}.tar"

    def prepare(self) -> None:
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.staging_root.mkdir(parents=True, exist_ok=True)
        self.stale_removed += remove_stale_temporaries(self.artifacts_dir)
        # Only this store's own files: ``<job id>.tar`` archives and per-job staging directories.
        for tar in self.artifacts_dir.glob("*.tar"):
            if tar.is_file() and not tar.is_symlink():
                tar.unlink(missing_ok=True)
                self.orphans_removed += 1
        for d in self.staging_root.iterdir():
            if d.is_dir() and not d.is_symlink():
                shutil.rmtree(d, ignore_errors=True)
                self.orphans_removed += 1
        if self.orphans_removed:
            log.info("removed %d artifacts/staging directories left by a previous process", self.orphans_removed)

    def check_staging_space(self, needed_bytes: int) -> None:
        """Raise ``ArtifactStorageError`` before an export that cannot fit."""
        check_free_space(self.staging_root, needed_bytes, self.reserve_bytes)

    # ------------------------------------------------------------- lifecycle
    def publish(self, staging_dir: Path, job_id: str) -> Path:
        t0 = self._clock()
        try:
            path = package_adapter(staging_dir, self.artifact_path(job_id), self.reserve_bytes)
        except Exception as exc:
            reason = failure_reason(exc)
            with self._lock:
                self._failures[reason] += 1
            # Structured, non-sensitive: reason and free space only (no job data, no paths).
            log.error("artifact publication failed: reason=%s free_bytes=%s", reason, self.free_bytes())
            raise
        dt = self._clock() - t0
        size = path.stat().st_size
        with self._lock:
            self._published += 1
            self._bytes += size
            self._seconds += dt
            self._max_seconds = max(self._max_seconds, dt)
        return path

    def record_failure(self, reason: str) -> None:
        """Count an export failure that happened before publication (e.g. writing staging)."""
        with self._lock:
            self._failures[reason] += 1

    def discard(self, job_id: str) -> None:
        """Best-effort removal of a failed job's archive and staging files."""
        self.artifact_path(job_id).unlink(missing_ok=True)
        shutil.rmtree(self.staging_dir(job_id), ignore_errors=True)

    def free_bytes(self) -> int | None:
        try:
            return int(shutil.disk_usage(self.artifacts_dir if self.artifacts_dir.exists() else self.artifacts_dir.parent).free)
        except OSError:
            return None

    def stats(self) -> dict:
        with self._lock:
            n = self._published
            return {
                "published": n,
                "published_bytes": self._bytes,
                "publish_seconds_mean": round(self._seconds / n, 4) if n else 0.0,
                "publish_seconds_max": round(self._max_seconds, 4),
                "failures": dict(self._failures),
                "stale_temporaries_removed": self.stale_removed,
                "orphans_removed": self.orphans_removed,
                "free_bytes": self.free_bytes(),
                "reserve_bytes": self.reserve_bytes,
            }
