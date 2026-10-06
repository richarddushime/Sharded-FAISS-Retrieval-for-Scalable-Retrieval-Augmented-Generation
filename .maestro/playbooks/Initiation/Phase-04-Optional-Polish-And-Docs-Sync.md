# Phase 04: Optional Polish and Documentation Sync

This phase finishes the OPTIONAL items from the review:
- an Amdahl reference curve on the strong-scaling figure
- one sentence on why this is an HPC-scale problem
- a pass that removes development-diary phrasing from the report
- a fix for the font-substitution warning
- the companion material (`docs/medium_article.md`, `ARTIFACT.md`, `README.md`, `experiments/README.md`, `docs/*.md` and the `Makefile`) brought in line with the final report, so no file in the repo contradicts it

Never run `git commit`, `git stash`, `git checkout`, `git reset` or create branches. Never modify existing files in `results/raw/`. Every number must match the current `paper/main.tex` and `results/raw/`. When in doubt, recompute it, don't copy it. Code comments follow the repo style: explain why, not what.

## Tasks

- [ ] Add an Amdahl reference curve to the strong-scaling speedup figure, and an HPC-scale sentence to the introduction:
  - In `paper/gen_assets.py` (`figure_speedup()`), compute a serial fraction f_s per kind from the E11 sequential rows: the time in phases that do not shrink with p (coordinator merge, plus any rank-0-only work) divided by T(1), taken from `phases_median_pass_s`. Draw S = 1/(f_s + (1 − f_s)/p) as a dashed line next to the ideal S = p, and add it to the legend.
  - Update the figure caption in `paper/main.tex`. Say that the curve is the Amdahl bound implied by the program's measured serial code, and that the gap between it and the data comes from shared resources (bandwidth, heterogeneous cores), not from serial code. Make sure this agrees with the Karp–Flatt discussion.
  - In the introduction's 'The problem in brief' paragraph, add one sentence on scale, computed from the data: exact search on trec-covid reads N·d·4 bytes per query. Compute it from `n_docs` = 171,332 and d = 384. 1,000 exact queries per second would therefore need that many bytes × 1,000 per second. Compare this with the peak bandwidth measured in `results/raw/bandwidth_probe.jsonl`.

- [ ] Remove development-diary phrasing from `paper/main.tex`: <!-- MAESTRO:MODEL tier="medium" effort="high" reason="Tone rewriting across a 20+ page report must keep every technical claim and number intact while changing only the framing; that needs sustained care rather than raw capability." -->
  - Use the `report-not-diary` skill if it is available in this environment. Otherwise apply its rule directly: restate each passage as a system fact, method, result or finding, with no narration of how the work evolved.
  - Grep for and review at least: `set out to`, `withdrawn`, `we found`, `turned out`, `initially`, `originally`, `previous version`, `earlier version`, `revision`, `now `, `no longer`, `was fixed`, `we discovered`, `during development`, `first attempt`, `it emerged`.
  - Keep corrections that matter scientifically, such as the overstated overlap metric. Phrase them as methodological statements ('the Σstages/wall ratio overstates overlap because …'), not as history.
  - Do not change any number, label, citation or figure/table reference. After editing, diff the set of numbers in the file before and after (a regex over digits) and confirm the set is unchanged.

- [ ] Fix the font-substitution warning in the LaTeX build:
  - Run `make paper` and find the exact `LaTeX Font Warning` lines in `paper/main.log` (the review noted an italic small-caps substitution). Note the input line numbers they cite.
  - Find the source construct at those lines (e.g. `\textsc` inside `\textit`/`\itshape`, or a small-caps font in a TikZ node) and apply the smallest fix that keeps the intended look, such as `\textup{\textsc{…}}` or removing the small caps in that one spot.
  - Rebuild and confirm the warning count in `main.log` is 0, with no new Overfull boxes.

- [ ] Update `docs/medium_article.md` to match the report:
  - Replace the old overlap metric (search `sequential_sum / wall_time`, around line 233) and its sample output (the `1.03×` output, around line 258). Use the method the report now uses: pipelined vs sequential wall time with the encoder warmed up. Use the measured values from `results/raw/pipeline_speedup.jsonl`.
  - Update every other number and claim in the article that the report has changed: the strong-scaling headlines from Phase 03, the time-to-solution framing, the end-to-end Amdahl bound, and the withdrawn trec-covid shard-sweep gain. Keep the article's tone and structure.

- [ ] Bring `ARTIFACT.md`, `README.md` and `experiments/README.md` in line with the final report:
  - `ARTIFACT.md`: check every claim C1–C10 against `paper/main.tex` and `results/raw/`, and update the numbers. Add claims for E11–E17 in the same format (claim, evidence file, reproduction command, paper section). Update the limitations list to match the report's Limitations section.
  - `README.md`: update headline results, the parallelism description (three levels, OpenMP inside FAISS, Thread-1/2/3 roles), and the list of experiments and `make` targets.
  - `experiments/README.md`: make sure E01–E17 are all listed with one-line descriptions matching their YAML `title`.

- [ ] Sync the remaining docs with the report: <!-- MAESTRO:MODEL tier="low" effort="medium" reason="Consistency edits across reference docs follow directly from the already-final report; the work is checking and copying, not designing." -->
  - `docs/single_machine_limits.md`: update L1–L7 with the new measurements (launch spread, wait/transfer split, E-core check, three-level run) and keep it consistent with the report's 'Limits of a Single Machine' section.
  - `docs/codebase_overview.md`, `docs/implementation.md`, `docs/overview_details.md`: document the new `run_scaling.py` options (`--launch`, `--split-wait`, peak RSS), `scripts/run_three_level.sh`, `scripts/probe_ecore_policy.py`, the coordinator-only encoder in MPI mode, and the corrected thread labels.
  - `docs/DATA.md` and `docs/data_manifest.json`: list every new `results/raw/` file with what produced it. If `data_manifest.json` carries hashes, recompute them the same way existing entries do (inspect how first).
  - `docs/failures.md`: make sure any D6/D8 failure recorded in Phase 02 follows the file's format.

- [ ] Add `Makefile` targets for the new experiments, mirroring the commands in their YAML specs:
  - `scaling-repeated` (E11/E13), `scaling-diagnostics` (E12, E14, E15, run sequentially), `ecore-check` (E16 probe and, when the check passes, the sweep) and `three-level` (E17).
  - Add each to `.PHONY` and to `make help` under 'Reproduce', in the style of the existing `scaling` and `pipeline-speedup` targets. Do not run the targets here; check them with `make -n <target>`.
  - Check that the commands in `experiments/E11`–`E17` match the targets exactly, and update one side if they differ.

- [ ] Rebuild and verify Phase 4:
  - Run `.venv/bin/python paper/gen_assets.py`, `make paper`, `.venv/bin/python -m ruff check src scripts tests paper` and `KMP_DUPLICATE_LIB_OK=TRUE .venv/bin/python -m pytest -q`.
  - Confirm zero font warnings, no undefined references and no new Overfull boxes compared with `Working/baseline_build.txt`.
  - Note the results in `.maestro/playbooks/Initiation/Working/phase04_result.md`.
