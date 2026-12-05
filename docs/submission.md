# Submission procedure (brief section 5)

## Candidates

The submitted configuration is the code constant `PRODUCTION_PROFILE` (`src/core/config.py`). Each candidate is
a release commit that changes only that constant, plus a notebook pinned to that commit:

| Candidate | Branch | Commit | Notebook |
|---|---|---|---|
| Primary: `adaptive-hybrid` | `release/adaptive-hybrid` | `acb872dc427af70ad7e9e4e79a4516535760aed6` | `notebooks/submission_adaptive-hybrid.ipynb` |
| Fallback: `optimized-single` | `release/optimized-single` | `4b851636853d88bef7c4e16604f7a00e7f2188fe` | `notebooks/submission_optimized-single.ipynb` |

Both commits are `feat/phase5-optimization` at `7a316a0` plus the one-line default change. They passed the CPU
suite (692 passed, 37 GPU tests deselected).

**Selected:** `adaptive-hybrid`, commit `acb872d` (tag `submission-v1`). Its official open-seed run (Kaggle
Notebook Version #3) scored 1.3268 with all gates passed. `optimized-single` was not run.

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

## Final checklist (brief 5.1)

- [x] Accelerator GPU T4 x2 and Internet on (Version #3).
- [x] Harness kit attached as input; the notebook verifies the SHA-256 of every kit file.
- [x] The solution is built in `/kaggle/working/solution` from the public repository at the pinned commit
      `acb872d`. `run.sh` is inside, and dependency versions are pinned.
- [x] `bash run_stand.sh /kaggle/working/solution /kaggle/working/stand-out` on the open seed. Score 1.3268,
      every gate passed.
- [ ] The results folder appears in the **saved** version's output (see "Verifying the saved output" below).
- [ ] Writeup published on the competition page with Notebook Version #3 attached (`docs/writeup.md`).
- [ ] Before 6 December 2026, 21:00 (UTC+5), no later version of this notebook is saved. Judging uses the
      latest saved version.

## Verifying the saved output (no rerun)

The data only exists if the version was made by **Save Version → Save & Run All (Commit)**. That mode reruns the
notebook in a fresh session and stores `/kaggle/working`. A *Quick Save* from an interactive session stores only
the code, never the files.

1. Open the notebook, then *Version history* (or the version selector). Version #3 should be labelled
   *Save & Run All* with status *Successful*. Its log ends at the summary cell.
2. On the notebook's public viewer page (not the editor), open the **Output** section for Version #3. A
   6.6 GB output may show *processing* for a while after the run, so reload later.
3. Without the web viewer: install `pip install kaggle`, create an API token (Settings → API), then run
   `kaggle kernels output <user>/<notebook-slug> -p ./v3-output`. This downloads the latest version's output and
   reruns nothing. Check `stand-out/score.md`, `stand-out/drive/score.json` and `submission/summary.json`.
4. If Version #3 was a Quick Save, or its output is missing, judging could still use the code, because the
   organizers take `/kaggle/working/solution` from the version and the notebook clones it. The brief also
   requires that "the results folder stays in the notebook output", though. In that case, and only then, run
   **Save Version → Save & Run All (Commit)** once with the same notebook. It is pinned to the same commit and
   takes about 50–70 min.
