"""Job completion: write the adapter files, publish the archive, mark the job done.

``Completer.complete(job, export)`` runs the completion of one trained job:

1. ``export(staging_dir)`` if the engine deferred writing the PEFT files (it
   holds a CPU copy of the adapter; the GPU is free already);
2. ``ArtifactStore.publish``: validate and atomically publish the tar;
3. ``job.mark_done(path)``, which itself requires every step to be reported;
4. cleanup (staging directory, scheduler bookkeeping).

Any failure marks the job ``failed`` with a classified reason. A job is never
``done`` before its archive is published, and never left ``running``.

With ``async_export`` the work runs on one background writer thread per
worker, so the GPU thread can start its next pass immediately. The queue is
bounded (``max_pending``): a full queue blocks the GPU thread instead of
holding unbounded CPU copies. ``drain`` waits for every pending completion
(shutdown), bounded by its timeout even if the queue is full; jobs still pending
after it are failed, never lost. A completion submitted after ``drain`` runs inline.
A job reaches exactly one terminal state: whichever of ``mark_done`` and
``mark_failed`` comes first wins (``Job`` enforces the transition), and the loser
never deletes the winner's archive (see ``GpuWorker._fail``).
Synchronous mode (the default) runs the same function inline.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from pathlib import Path
from typing import Callable, Optional

from src.adapters.export import failure_reason
from src.adapters.store import ArtifactStore
from src.core.jobs import Job, JobStatus

log = logging.getLogger(__name__)

ExportFn = Callable[[Path], None]


class Completer:
    def __init__(
        self,
        store: ArtifactStore,
        on_done: Callable[[Job], None],
        on_failed: Callable[[Job, str], None],
        cleanup: Callable[[Job], None],
        async_export: bool = False,
        max_pending: int = 4,
        name: str = "completer",
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._store = store
        self._on_done = on_done
        self._on_failed = on_failed
        self._cleanup = cleanup
        self._async = async_export
        self._clock = clock
        self._q: "queue.Queue[Optional[tuple[Job, Optional[ExportFn]]]]" = queue.Queue(maxsize=max(1, max_pending))
        self._thread: Optional[threading.Thread] = None
        self._name = name
        self._lock = threading.Lock()
        self._pending: dict[str, Job] = {}
        self._closed = False
        self.completed = 0
        self.failed = 0
        self.export_seconds = 0.0
        self.max_queue_depth = 0

    # ------------------------------------------------------------- core work
    def _run(self, job: Job, export: Optional[ExportFn]) -> None:
        t0 = self._clock()
        try:
            staging = self._store.staging_dir(job.id)
            if export is not None:
                staging.mkdir(parents=True, exist_ok=True)
                try:
                    export(staging)
                except Exception as exc:
                    self._store.record_failure(failure_reason(exc))
                    raise
            path = self._store.publish(staging, job.id)
            job.mark_done(path)
        except Exception as exc:
            reason = failure_reason(exc)
            log.warning("completion failed (%s)", reason)
            with self._lock:
                self.failed += 1
            self._store.artifact_path(job.id).unlink(missing_ok=True)
            self._on_failed(job, reason)
        else:
            with self._lock:
                self.completed += 1
            try:
                self._on_done(job)  # counters only; the job is already done
            except Exception:
                log.exception("on_done callback raised")
        finally:
            with self._lock:
                self.export_seconds += self._clock() - t0
                self._pending.pop(job.id, None)
            try:
                self._cleanup(job)
            except Exception:
                log.exception("cleanup after completion raised")

    def complete(self, job: Job, export: Optional[ExportFn] = None) -> None:
        with self._lock:
            inline = not self._async or self._closed
        if inline:
            self._run(job, export)
            return
        self._ensure_thread()
        with self._lock:
            self._pending[job.id] = job
        self._q.put((job, export))  # blocks while the queue is full (backpressure)
        with self._lock:
            self.max_queue_depth = max(self.max_queue_depth, self._q.qsize())

    # ------------------------------------------------------------- async writer
    def _ensure_thread(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._loop, name=self._name, daemon=True)
            self._thread.start()

    def _loop(self) -> None:
        while True:
            item = self._q.get()
            try:
                if item is None:
                    return
                self._run(*item)
            except Exception:  # _run never raises; keep the writer alive regardless
                log.exception("completion writer error")
            finally:
                self._q.task_done()

    def pending(self) -> int:
        with self._lock:
            return len(self._pending)

    def drain(self, timeout: Optional[float] = None) -> None:
        """Finish every queued completion; fail whatever is still pending after ``timeout``."""
        with self._lock:
            self._closed = True
        if self._thread is None:
            return
        end = None if timeout is None else time.monotonic() + timeout
        try:
            self._q.put(None, timeout=timeout)  # bounded even when the queue is full
        except queue.Full:
            log.error("export queue still full at shutdown; failing what is pending")
        self._thread.join(None if end is None else max(0.0, end - time.monotonic()))
        with self._lock:
            leftovers = list(self._pending.values())
            self._pending.clear()
        for job in leftovers:
            if job.status is JobStatus.RUNNING:
                self._on_failed(job, "ShutdownBeforeExport")

    def stats(self) -> dict:
        with self._lock:
            return {
                "async": self._async,
                "pending": len(self._pending),
                "completed": self.completed,
                "failed": self.failed,
                "export_seconds": round(self.export_seconds, 3),
                "max_queue_depth": self.max_queue_depth,
            }
