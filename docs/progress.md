# Progress log

## Phase 1: Backend foundation (2026-12-03)

Status: **complete (CPU-only)**.

- Implemented the API contract, validation (always 400), uniform-404 bearer auth, the 409 response for adapters that are not ready, and `/v1/stats` readiness gating.
- Implemented the thread-safe job model and registry, the two-tier deterministic scheduler with anti-starvation and a preemption hook, the worker pool, and atomic tar packaging.
- The production engine is `UnavailableEngine`, so the service correctly reports not-ready.
- The CPU test suite passes using a test-only fake engine (`pytest`: 144 passed).
- No GPU work was done and no benchmark numbers exist yet. All hypotheses are Pending.

## Next: Phase 2 (planned, not started)

See the roadmap in `AGENTS.md`.
