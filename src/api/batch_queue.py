"""
Async batch job queue for the sentiment analysis API.

Provides non-blocking batch processing for large payloads (>100 texts).
Jobs are stored in-memory with status tracking; results are polled
via the /predict/batch/jobs/{job_id} endpoint.
"""
import uuid
import time
import threading
from enum import Enum
from typing import Dict, Optional, List
from dataclasses import dataclass, field
from src.utils.logger import get_logger

logger = get_logger("BatchQueue")


class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


@dataclass
class BatchJob:
    job_id: str
    texts: List[str]
    status: JobStatus = JobStatus.QUEUED
    results: Optional[List[dict]] = None
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    latency_ms: Optional[float] = None

    def duration_ms(self) -> Optional[float]:
        if self.started_at and self.finished_at:
            return round((self.finished_at - self.started_at) * 1000, 2)
        return None


class BatchJobQueue:
    """Thread-safe in-memory queue with background worker thread."""

    MAX_JOBS = 500  # LRU eviction beyond this limit

    def __init__(self):
        self._jobs: Dict[str, BatchJob] = {}
        self._lock = threading.Lock()
        self._queue: list = []
        self._queue_cond = threading.Condition(self._lock)
        self._worker = threading.Thread(target=self._run, daemon=True, name="batch-worker")
        self._worker.start()
        logger.info("BatchJobQueue worker started.")

    def submit(self, texts: List[str]) -> str:
        """Enqueue a new batch job and return its job_id."""
        job_id = str(uuid.uuid4())
        job = BatchJob(job_id=job_id, texts=texts)
        with self._queue_cond:
            self._jobs[job_id] = job
            self._queue.append(job_id)
            self._evict_old_jobs()
            self._queue_cond.notify()
        logger.info(f"Queued batch job {job_id} with {len(texts)} texts.")
        return job_id

    def get(self, job_id: str) -> Optional[BatchJob]:
        """Return job metadata by ID, or None if not found."""
        with self._lock:
            return self._jobs.get(job_id)

    def _evict_old_jobs(self):
        """Remove oldest DONE/FAILED jobs if capacity exceeded (called under lock)."""
        if len(self._jobs) <= self.MAX_JOBS:
            return
        done = [jid for jid, j in self._jobs.items()
                if j.status in (JobStatus.DONE, JobStatus.FAILED)]
        done.sort(key=lambda jid: self._jobs[jid].finished_at or 0)
        for jid in done[:max(1, len(done) // 2)]:
            del self._jobs[jid]

    def _run(self):
        """Background worker: pops jobs from the queue and processes them."""
        while True:
            with self._queue_cond:
                while not self._queue:
                    self._queue_cond.wait()
                job_id = self._queue.pop(0)
                job = self._jobs.get(job_id)

            if job is None:
                continue

            job.status = JobStatus.RUNNING
            job.started_at = time.time()

            try:
                from src.api.model_loader import get_model
                module = get_model()
                results = []
                for text in job.texts:
                    raw = module.predict(text)
                    if raw:
                        results.append(raw)
                job.results = results
                job.status = JobStatus.DONE
            except Exception as e:
                job.error = str(e)
                job.status = JobStatus.FAILED
                logger.error(f"Batch job {job_id} failed: {e}")
            finally:
                job.finished_at = time.time()
                logger.info(
                    f"Batch job {job_id} finished: "
                    f"status={job.status}, texts={len(job.texts)}, "
                    f"duration={job.duration_ms()}ms"
                )


# Singleton instance
_queue_instance: Optional[BatchJobQueue] = None
_q_lock = threading.Lock()


def get_batch_queue() -> BatchJobQueue:
    global _queue_instance
    if _queue_instance is None:
        with _q_lock:
            if _queue_instance is None:
                _queue_instance = BatchJobQueue()
    return _queue_instance
