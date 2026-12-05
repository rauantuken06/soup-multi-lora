# Submission procedure (brief section 5)

## Candidates

The submitted configuration is the code constant `PRODUCTION_PROFILE` (`src/core/config.py`). Each candidate is
a release commit that changes only that constant, plus a notebook pinned to that commit:

| Candidate | Branch | Commit | Notebook |
|---|---|---|---|
| Primary: `adaptive-hybrid` | `release/adaptive-hybrid` | `acb872dc427af70ad7e9e4e79a4516535760aed6` | `notebooks/submission_adaptive-hybrid.ipynb` |
| Fallback: `optimized-single` | `release/optimized-single` | `4b851636853d88bef7c4e16604f7a00e7f2188fe` | `notebooks/submission_optimized-single.ipynb` |

Both commits are `feat/phase5-optimization` at `7a316a0` plus the one-line default change. They passed the CPU
suite (692 passed, 37 GPU tests deselected). Neither has an official run yet.

The rollback point is `c27dba0`, the Phase 5 commit validated on Kaggle. The only official result that passes
every gate is `stable` (1.1746). It is below the 1.2 threshold.

## Running one candidate on Kaggle

1. Kaggle → *Create* → *New Notebook* → *File* → *Import Notebook*, and upload the candidate's `.ipynb`.
2. Settings: Accelerator **GPU T4 x2**, Internet **on**. *Add Input*: the harness kit dataset
   `alymbekait/soup-harness-kit`.
3. **Save Version → Save & Run All (Commit)**. No cell needs editing. The run takes about 50–70 min
   (install, model download, then about 40 min of harness).
4. When it finishes, open the version's *Output*: `submission/summary.json`, `stand-out/score.md`.

The notebook refuses to start a second harness while one is alive, and re-attaches to it instead. It never
renames or deletes a live results folder. It aborts if the live service reports a profile other than the
expected one.

## Decision rule

1. Run `submission_adaptive-hybrid.ipynb` first.
2. If it passes every gate (api, quality, isolation, all four scenarios) with score ≥ 1.2, that saved
   version is the submission. Optionally also run the fallback, and keep whichever passing run scores higher.
3. If it fails a gate, or scores below 1.29 (the geo-mean of ratios that `optimized-single` measured), run
   `submission_optimized-single.ipynb`. Submit whichever passing run scores higher.
4. If neither passes, the best passing configuration is `stable` (1.1746, below the threshold).
5. Attach the chosen notebook version to the writeup (`docs/writeup.md`, with section 4 filled from that
   version's output), and merge the chosen release branch into `feat/phase5-optimization`, then `main` via a PR.

Judging takes `/kaggle/working/solution` from the latest notebook version saved before
**6 December 2026, 21:00 (UTC+5)**. Do not save a newer version of the attached notebook with a different
commit after choosing.
