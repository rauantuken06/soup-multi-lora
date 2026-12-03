# Performance hypotheses

Every hypothesis stays **Pending** until it has been measured on the Kaggle 2 x T4 environment. Do not enter numbers that were not measured, and record the exact notebook or commit used for each result.

| ID | Hypothesis | How tested | Numerical result | Conclusion |
|---|---|---|---|---|
| H1 | Keeping one persistent frozen FP16 Qwen3-0.6B per GPU, loaded once at startup, removes per-job model-load cost without hurting isolation. | Compare per-job wall time (load + train) with persistent-model train time on identical jobs; verify adapters match fresh-process training bit-for-bit or within tolerance. | Pending | Pending |
| H2 | Shared multi-LoRA forward/backward passes (several jobs' adapters applied in one batched pass over the frozen base) raise GPU utilization and throughput versus sequential per-job training, while keeping each adapter's gradients and optimizer state independent. | Throughput (tokens/s, jobs/min) for N = 1, 2, 4, 8 concurrent adapters; numerical equivalence of per-adapter loss curves versus solo training with the same seed. | Pending | Pending |
| H3 | Computing logits (lm_head) only at assistant/answer token positions cuts memory and time without changing the loss. | Peak memory and step time with full versus answer-only logits; loss equality on fixed batches. | Pending | Pending |
| H4 | Length-aware batching (grouping examples or jobs of similar token length) reduces padding waste and step time. | Padding ratio and step time on mixed-length datasets, with and without length grouping, keeping per-job optimizer-step semantics. | Pending | Pending |
| H5 | Fused AdamW (`torch.optim.AdamW(fused=True)`) over FP32 LoRA parameters reduces optimizer-step overhead. | Optimizer step time and end-to-end job time, fused versus foreach versus for-loop; check parameter equality. | Pending | Pending |
| H6 | Deadline-aware scheduling (EDF for fast jobs, urgency promotion for batch jobs, step-boundary preemption) improves the competition score versus FIFO. | Replay a mixed fast/batch arrival trace; compare deadline hit rate and score proxy for FIFO versus the Phase 1 policy versus calibrated variants. | Pending | Pending |
