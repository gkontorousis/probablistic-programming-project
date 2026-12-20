# Research & Engineering Orchestration (`AGENTS.md`)

## 1. Workspace & Reproducibility Conventions
- **Environment & Tooling:** Use the project's configured runtime, virtual environment, and existing execution scripts. Run a quick dependency/environment sanity check before launching full experiments.
- **Git & Worktree Hygiene:** Perform code modifications inside the assigned Git worktree. Keep monitoring-only tasks strictly read-only. Never overwrite existing result directories, logs, or checkpoints without explicit user authorization.
- **Reproducibility & Records:**
  - Preserve agreed dataset splits, random seeds, hyperparameters, and compute budgets across baseline comparisons.
  - Record every executed experiment (exact command, git commit hash, environment state, data provenance, split, seeds, and artifact paths) in the project's designated run record.
  - Document substantive AI-assisted architecture, code, or analysis contributions if required by the project's disclosure policy. No need to be overly verbose or detailed -- bullet point format is good.

---

## 2. Subagent Delegation Policy (Opt-In Only)
The main orchestrator owns all research reasoning, literature synthesis, source code, and script execution directly **unless** one of two conditions is met:
1. **Explicit User Request:** The user mentions a subagent by name or explicitly asks to delegate (e.g., *"use `lit-scout`"*, *"have `experiment-runner` launch this"*).
2. **Ask-First Recommendation:** Do **not** spawn subagents autonomously. When a task crosses one of the high-value thresholds below, briefly ask whether to delegate to the matching subagent before proceeding:
   - **`lit-scout`:** When proposing a new architecture, loss, or baseline that requires broad literature discovery (3+ search queries) and keeping raw search noise out of the main context would help.
   - **`ml-literature-auditor`:** When locking in contested empirical claims, experimental designs, or Related Work justifications that require auditing baseline parity and ablations.
   - **`experiment-runner`:** When launching training/evaluation scripts that generate noisy logs or long runtimes, or checking active background jobs.
   - **`critical-reviewer`:** Before finalizing or running probabilistic programming / Bayesian inference proposals, models, diagnostics, or predictive evaluation plans (pass explicit file paths/excerpts and any pilot results).

---

## 3. Standard Subagent Contracts (When Invoked)
Whenever `experiment-runner` is invoked, pass this exact header:
- `MODE:` `short` | `long` | `check`
- `RUN_NAME:` descriptive slug for the run and its log file
- `COMMAND:` exact command to run (or `JOB_ID` + `LOG_PATH` when `MODE: check`)

**Mode Definitions:**
- **`MODE: short`:** Smoke tests, sanity checks, and runs under ~15 minutes (blocks until terminal state).
- **`MODE: long`:** Multi-hour or batch-queued jobs (checks for duplicates, launches detached, performs a 60–90s startup health check, records the active `JOB_ID` / `LOG_PATH`, and returns immediately).
- **`MODE: check`:** Polls a previously launched `JOB_ID` / `LOG_PATH` without altering the running process.

---

## 4. Failure & Escalation Rules
- If an experiment crashes, hits numerical instability (`NaN`/`Inf`), or encounters a resource failure, **do not** silently alter model architecture, loss functions, or hyperparameters. Diagnose the root cause from the traceback and confirm changes before relaunching.
- Ground final interpretations strictly in observed metrics and artifact paths.

## 5. Report Workflow
- Edit the report source and bibliography in `report/` (primarily `report/report.tex` and `report/references.bib`). Keep the conference style files and source figures alongside them.
- Compile the report only by running `./report/compile.sh` from the repository root. Do not run `pdflatex`, `latexmk`, or BibTeX directly for this report.
- The script writes LaTeX intermediate files under `report/cache/` and places the finished PDF at `report/report.pdf`. Keep generated intermediates in the cache directory.
- After editing report content or references, run the compile script and inspect its result. Resolve compilation errors before reporting the document as built.
