# Phase 05: Final Verification and Submission Review

This phase checks that the report is ready to submit:
- the code passes lint, tests and the offline smoke tier
- a clean rebuild produces the PDF with no undefined references, no overfull boxes and no font warnings
- every number in the report traces back to `results/raw/`
- every implementation claim matches the code
- the report follows the HPC progression the professor expects

It ends with a remark-by-remark review document that lists what changed, where, and what remains a stated limitation. Never run `git commit`, `git stash`, `git checkout`, `git reset` or create branches. Never modify existing files in `results/raw/`. If a check finds a mismatch, fix the report (or the generator), not the data. Review documents go in `docs/review/` with YAML front matter and `[[wiki-links]]` between them.

## Tasks

- [ ] Run the full code checks and fix anything that fails:
  - `.venv/bin/python -m ruff check src scripts tests paper`
  - `KMP_DUPLICATE_LIB_OK=TRUE .venv/bin/python -m pytest -q`
  - `make smoke` (the offline reproduction tier)
  - Record the pass counts in `.maestro/playbooks/Initiation/Working/phase05_checks.md`, next to the baseline from `Working/baseline_build.txt`.
  - Any test that passed at baseline and fails now is a regression caused by this playbook. Fix the cause.

- [ ] Do a clean rebuild of all figures, tables and the PDF, then audit the build:
  - Run `make -C paper distclean` (plain `clean` keeps `main.pdf`, so LaTeX may not rerun and `main.log`, which `clean` deletes, would be missing), then `.venv/bin/python paper/gen_assets.py`, then `make paper`. Confirm `paper/main.log` exists and is newer than `paper/main.tex`.
  - In `paper/main.log`, require zero `undefined` references and citations, zero `Overfull \hbox`/`\vbox` and zero `LaTeX Font Warning`. Check that `bibtex` reports no missing entries in `paper/main.blg`.
  - Check that every `\includegraphics{…}` and `\input{tables/…}` in `main.tex` exists and is listed in `paper/figures/figures.manifest.json` with up-to-date hashes (`test_figure_manifest_matches_the_results_it_cites` covers the results side). Exception: `figures/callgraph_s4.pdf` and `tables/profile_hotspots.tex` come from the cProfile/gprof2dot profiling run, not from `results/raw/`, and are not produced by `gen_assets.py`; list them as hand-produced profiling assets in `phase05_checks.md` and do not invent manifest entries for them.
  - List any file in `paper/figures/` or `paper/tables/` that `main.tex` never uses. Remove an orphan only if `gen_assets.py` no longer generates it; otherwise stop generating it and then remove it.
  - Record the page count.

- [ ] Audit every number in the report against the raw data: <!-- MAESTRO:MODEL tier="high" effort="high" reason="An exhaustive claim-by-claim trace over a long report is where a wrong number is most likely to survive. It needs sustained precision and judgment about which value each sentence actually cites." -->
  - Write `.maestro/playbooks/Initiation/Working/audit_numbers.py`. It extracts every quantitative statement from `paper/main.tex`: speedups (×), percentages, times (s, ms), bandwidths (GB/s), memory sizes (MB/GB), recall values, counts of queries/docs/ranks/threads, and model parameters. It skips numbers inside the generated `\input{tables/…}` files, which are checked by the manifest.
  - Recompute each one from `results/raw/` (reusing the loaders in `paper/gen_assets.py` by importing it, not by copying code).
  - Write `docs/review/number-audit.md` with front matter (`type: report`, `title: Report Number Audit`, `created: <today>`, `tags: [hpc, audit, reproducibility]`, `related: ['[[submission-review]]', '[[implementation-consistency]]']`). It holds one table: report location (section + line), quoted claim, recomputed value, source file and field, and status (match / rounded / MISMATCH).
  - Fix every MISMATCH in `main.tex`, then rerun the script until there are none. Numbers that are calculated rather than measured (e.g. the memory model) must say 'calculated' in the text.

- [ ] Check that the implementation matches the report (professor criterion 15): <!-- MAESTRO:MODEL tier="high" effort="high" reason="Distinguishing implemented, measured and proposed parallelism across MPI, OpenMP, pipeline and hybrid claims requires reading code paths carefully against nuanced prose." -->
  - For each claim, find the code that implements it and the result file that measures it (cite file:line):
    - MPI implemented
    - OpenMP implemented (inside FAISS)
    - hybrid MPI + OpenMP
    - task parallelism / pipeline with concurrent stages
    - the coordinator merge
    - the straggler timeout
    - WAN emulation
    - the multi-node launcher
  - Classify each as implemented + measured, implemented but not measured, or proposed only. Check that the report uses the same classification wherever it mentions the feature.
  - Compare every parameter stated in the report with the script defaults and the recorded result rows: queries, batch, k, m, nlist, nprobe, reps, warm-up, thread counts, shard counts and corpus sizes. Fix the report where they differ.
  - Write `docs/review/implementation-consistency.md` with front matter (`type: analysis`, `tags: [hpc, consistency, mpi, openmp]`, `related: ['[[submission-review]]', '[[number-audit]]']`), containing the table and the list of fixes made.

- [ ] Check the report structure and required figures against the HPC progression:
  - Confirm the section order follows Problem → FAISS explanation → sequential algorithm → sequential complexity → task dependency / interaction graphs → parallelization strategy → MPI / OpenMP / hybrid implementation → experimental setup → performance results → speedup / efficiency → scaling analysis → limitations → conclusion. Profiling must come before the Conclusion.
  - Confirm each required figure exists and is referenced in the text:
    - sequential algorithm diagram
    - task dependency graph
    - task interaction graph
    - MPI architecture
    - MPI + OpenMP kernel layout
    - speedup vs p with the ideal and Amdahl lines
    - MPI vs OpenMP vs hybrid curves
    - efficiency vs p
    - T(p) time to solution
    - compute/communication breakdown
    - end-to-end Amdahl plot
  - Confirm that the abstract, introduction and conclusion all state both the kernel scaling result (with the time-to-solution qualifier) and the end-to-end result with its Amdahl explanation.
  - Fix any ordering or missing-reference problem in `main.tex`. Note the checks in `Working/phase05_checks.md`.

- [ ] Final rebuild after all audit fixes:
  - Run `.venv/bin/python paper/gen_assets.py`, `make paper`, `.venv/bin/python -m ruff check src scripts tests paper` and `KMP_DUPLICATE_LIB_OK=TRUE .venv/bin/python -m pytest -q` once more.
  - Confirm zero undefined references, overfull boxes and font warnings, and a fully passing test suite.
  - Confirm that the pre-existing files in `results/raw/` still match the SHA-256 of `Working/snapshot-before-phase01/raw/` (the snapshot stores `results/raw/` as `raw/`).

- [ ] Write the final submission review `docs/review/submission-review.md`:
  - Front matter: `type: report`, `title: Final Report Submission Review`, `created: <today>`, `tags: [hpc, review, submission]`, `related: ['[[number-audit]]', '[[implementation-consistency]]']`.
  - Section A: a table of the professor's eight remarks (plus review criteria 9–16: trend analysis, poor speedup, efficiency, communication vs computation, memory, methodology, consistency, structure). Columns: addressed?, where (section/figure/table label and page), and what changed in this playbook.
  - Section B: what was implemented, measured or only proposed, using the classification from [[implementation-consistency]].
  - Section C: the new experiments E11–E17 with one-line measured outcomes (including any that failed or were skipped, such as D6 if the policy check failed).
  - Section D: the remaining limitations, stated plainly: no multi-node runs, no real network cost, an end-to-end speedup bounded near 1/f_enc with a single GPU encoder, replicated encoders (D7) not tested, real BEIR queries not used.
  - Section E: a verdict (Ready for submission / Minor revisions / Major revisions), with a two-sentence justification based on the checks above.

## Manual Follow-Up (not executed by Auto Run)

- Read the final `paper/main.pdf` end to end and judge whether the tone and figures are ready to hand in.
- Commit the revision yourself (the playbook never touches git), or stash it on a branch if you want to keep `main` clean.
- Decide whether to ask the professor about cluster access for the multi-node runs listed under Future Work.
- Submit the report.
