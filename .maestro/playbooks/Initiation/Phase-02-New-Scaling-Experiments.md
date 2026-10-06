# Phase 02: New Scaling Experiments (D1–D6, D8)

This phase runs the experiments that make the HPC performance section convincing. It instruments the strong-scaling kernel and then runs:
- D1: three independent launches of the scaling sweep, so error bars cover launch-to-launch variation.
- D2: a timed barrier before each collective, to separate waiting from data transfer.
- D3: peak memory per rank.
- D4: batch sizes from 30 to 480.
- D5: more work per query (nprobe 16 → 160; 165 centroids per rank at r=10 is the ceiling, see the D5 task).
- D6: a curve on the efficiency cores only, run only if `taskpolicy -b` is verified to restrict work to them.
- D8: one run with all three parallelism levels active on the reference machine (the transport comparison already combined them, but only inside Linux containers).

Each experiment gets a YAML spec under `experiments/`, raw results in a new file under `results/raw/`, and a loader plus a figure or table in `paper/gen_assets.py`. The report text is written in Phase 03.

Ground rules for every task:
- Never run `git commit`, `git stash`, `git checkout`, `git reset` or create branches.
- Never overwrite, truncate or append to an existing file in `results/raw/`. Every experiment writes a new file. `scripts/run_scaling_sweep.sh` truncates its output file unless `APPEND=1`, so always pass a new output path.
- Run experiments one at a time, never two at once, at the current workload size. The laptop (Apple M4, 4P+6E cores, 16 GB) struggles under parallel heavy jobs.
- If a command may run longer than the tool timeout, start it with `nohup … > .maestro/playbooks/Initiation/Working/<name>.log 2>&1 &` and poll the log until it finishes.
- Before each timed experiment, record `sysctl -n vm.loadavg`. If the 1-minute load is above 3, wait 60 s and check again, up to 10 minutes, then proceed and note the load.
- Do not predict results in specs or docs. Claims are written from the measured data after the run.
- Code comments follow the repo style: explain why, not what.

## Tasks

- [ ] Instrument `scripts/run_scaling.py` and `scripts/run_scaling_sweep.sh`, keeping the default timing path byte-for-byte equivalent in behaviour: <!-- MAESTRO:MODEL tier="high" effort="high" reason="Adding barriers and per-rank timing to an MPI timing loop can silently change what the existing phases measure. Getting the wait/transfer attribution right across ranks needs careful reasoning." -->
  - `--launch INT` (default 0), stored as `"launch"` in every output row, so independent launches can share one file.
  - Memory per rank, two values. (1) Peak: a small helper `_peak_rss_bytes()` built on `resource.getrusage(resource.RUSAGE_SELF).ru_maxrss`; macOS reports bytes and Linux reports KiB, so normalize on `sys.platform`; store as `"maxrss_bytes_by_rank"`. (2) Current resident size after the timed passes, read without new dependencies (`psutil` is not installed) via `subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())])` (KiB on both platforms); store as `"rss_after_passes_bytes_by_rank"`. Gather both to rank 0 with `comm.gather` after the timed passes. Why both: the peak covers the whole process lifetime, and every rank fancy-indexes the full memory-mapped 251 MB `vectors.npy` while building its shard (`vecs_all[mask]`, `run_scaling.py` ~line 161), so the peak includes that file on every rank and will not fall as N/r. Those file-backed pages are shared, so summing RSS across ranks over-counts them; say so wherever a total is reported.
  - `--split-wait` flag, off by default. When set, insert a timed `comm.Barrier()` immediately before `Bcast`, before the first `Allgather` and before the first `Gather` in `one_pass()`. Accumulate those barrier times as `wait_bcast`, `wait_allgather` and `wait_gather`, so `bcast`, `allgather` and `gather` then measure transfer only. With the flag set, also gather every rank's median-pass phase dict to rank 0 and store it as `"phases_median_pass_s_by_rank"`, because rank 0's view alone hides which rank waits. With the flag off, the loop must execute exactly the same calls as now.
  - Extend `"env"` with `python` (`platform.python_version()`), `mpi4py` (`mpi4py.__version__`), `faiss_compile_options` (`faiss.get_compile_options()` if available) and `omp_num_threads_env` (`os environ OMP_NUM_THREADS`).
  - Do not change the nprobe guard. `run_scaling.py` (~lines 181–183) already sets `nprobe_local = min(nprobe, nlist // ranks)` and exits when a centroid slice is smaller than nprobe; that exit protects the exactness of the two-phase search (each rank must be able to return every one of its cells that is in the global top-nprobe). With nlist = 1655 the smallest slice is 165 at r=10 and 206 at r=8, so D5 stays at nprobe ≤ 160. Removing or "clamping" the guard would silently break the same-result property.
  - The queries-multiple-of-batch guard already exists (`run_scaling.py` ~line 149) but runs after `from mpi4py import MPI`. Move it (and any other pure argument validation) into a `validate_args()` called before the MPI import, so the test below can exercise it without MPI.
  - In `scripts/run_scaling_sweep.sh`, add an optional `EXTRA_ARGS` environment variable that is passed through to `run_scaling.py` (empty by default), and document it in the header comment next to `APPEND`.

- [ ] Write tests for the instrumentation in a new `tests/test_scaling_instrumentation.py`:
  - Look at `tests/conftest.py` first and reuse its path setup (it already adds `scripts/` to `sys.path`).
  - Unit-test `_peak_rss_bytes()`: it returns a positive int, and the value is on the bytes scale (> 1 MB for a running Python process) on both platforms. Use `monkeypatch` on `sys.platform` and on the rusage result to check the normalization.
  - Test that the argument parser accepts `--launch`, `--split-wait`, `--batch` and `--nprobe`, and that the defaults leave `split_wait` off. If the parser is built inline in `main()`, extract a `build_parser()` function first. This is a behaviour-preserving refactor.
  - Test the queries-not-a-multiple-of-batch guard through `validate_args()`.
  - Do not require MPI or indexes in these tests. They are part of the offline smoke tier.

- [ ] Run the new tests and a tiny live smoke of the instrumented kernel:
  - `KMP_DUPLICATE_LIB_OK=TRUE .venv/bin/python -m pytest -q tests/test_scaling_instrumentation.py`, then the full suite. Fix failures.
  - Live smoke, writing only to the Working folder: `KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 mpirun --bind-to none -np 2 .venv/bin/python scripts/run_scaling.py --kind ivf_sq8 --queries 480 --reps 1 --launch 9 --split-wait --out .maestro/playbooks/Initiation/Working/smoke_scaling.jsonl`. Run it once more without `--split-wait`.
  - Check that both rows have `launch`, `maxrss_bytes_by_rank` and `rss_after_passes_bytes_by_rank` with 2 entries each (expect the peak to be at least the ~251 MB vector file), and the new env keys. Check that the split row has the `wait_*` phases and `phases_median_pass_s_by_rank`. Recall must equal the recall of the matching row in `results/raw/scaling_ivf_sq8.jsonl` for r=2 to within ties.

<!-- MAESTRO:HITL reason="Close VS Code, browsers and other heavy apps so the timing runs (D1–D8) measure an otherwise idle machine; keep the laptop on mains power, then resume" -->

- [ ] D1 + D3: run three independent launches of the full scaling sweep for all three index types:
  - For each launch L in 1, 2, 3, and each kind with its query count from the `Makefile` `scaling` target (`ivf_flat 3840`, `ivf_sq8 3840`, `flat 480`), run `PY=.venv/bin/python EXTRA_ARGS="--launch L" bash scripts/run_scaling_sweep.sh <kind> <queries> results/raw/scaling_repeated_<kind>.jsonl`. Use `APPEND=1` for launches 2 and 3.
  - For launch 2, pass the default `CONFIGS` list in reverse order (set `CONFIGS` explicitly), so drift over time is not tied to p.
  - Order the work launch-major (launch 1 for all kinds, then launch 2, then launch 3), so the three launches of one configuration are separated in time.
  - When done, check that each file has 21 rows per launch (63 total) and that every row has `maxrss_bytes_by_rank` and `rss_after_passes_bytes_by_rank`. If a launch fails partway, delete only that launch's rows (filter on `launch`) before rerunning it.
  - Save the per-launch load averages and total durations in `.maestro/playbooks/Initiation/Working/d1_notes.md`.

- [ ] D2: run the wait/transfer split as a single diagnostic launch:
  - For each of `ivf_flat 3840`, `ivf_sq8 3840` and `flat 480`, run `CONFIGS="2x1 4x1 6x1 8x1 10x1 2x5 5x2" EXTRA_ARGS="--split-wait" bash scripts/run_scaling_sweep.sh <kind> <queries> results/raw/scaling_wait_split_<kind>.jsonl`. Pass `PY=.venv/bin/python`.
  - Check that every row has per-rank phases and that `wait_* + transfer` per collective is close to the corresponding phase in the matching D1 row. The barrier adds its own synchronisation, so record the difference in wall time against D1 in `Working/d2_notes.md` and do not hide it.

- [ ] D4: run the batch-size sweep at p=4 and p=10:
  - For `ivf_sq8` and `ivf_flat` with 3840 queries, and batch B in 40, 60, 120, 240, 480 (every value divides 3840 and splits evenly over 4, 5 and 10 threads, the property the default 120 was chosen for; 30 would give 4 threads 7.5 queries each), run `CONFIGS="1x1 1x4 4x1 1x10 10x1 2x5" EXTRA_ARGS="--batch B" bash scripts/run_scaling_sweep.sh <kind> 3840 results/raw/scaling_batch_<kind>.jsonl`. Use `APPEND=1` after the first batch value. `1x1` is included so every batch size has its own T(1).
  - Check that every (batch, config) pair is present and that recall is constant across configurations for the same batch.

- [ ] D5: run the work-per-query sweep (nprobe 16 → 160):
  - For `ivf_sq8` and `ivf_flat`, use 960 queries for every nprobe value so the work per run grows only through nprobe, and keep runtime light. For nprobe N in 16, 64, 160, run `CONFIGS="1x1 1x4 4x1 1x10 10x1 2x5" EXTRA_ARGS="--nprobe N" bash scripts/run_scaling_sweep.sh <kind> 960 results/raw/scaling_nprobe_<kind>.jsonl`. Use `APPEND=1` after the first nprobe value.
  - nprobe must stay ≤ 165 (the smallest centroid slice at r=10, `nlist // 10` with nlist = 1655); at 256 the `10x1` configuration exits by design and `set -e` in the sweep script aborts the rest of the list. Before running everything, time one `1x1` run at nprobe=160. If a single configuration takes more than about 3 minutes, lower the query count to 480 for all nprobe values of that kind, and record why in `Working/d5_notes.md`.
  - Check that recall rises with nprobe and is constant across configurations at the same nprobe.

- [ ] D6: verify whether `taskpolicy -b` really restricts work to the efficiency cores, and run the E-core curve only if it does: <!-- MAESTRO:MODEL tier="high" effort="high" reason="The experiment is only valid if the macOS scheduling policy is shown to confine work to E-cores. Designing a convincing check without root tools and deciding honestly whether it passed needs careful reasoning." -->
  - Read `man taskpolicy`. Write `scripts/probe_ecore_policy.py`. It times a fixed CPU-bound kernel, such as a fixed-size numpy float32 matmul with BLAS threads controlled per run, or a FAISS flat search with `faiss.omp_set_num_threads`. Run it with 1, 4, 6 and 10 threads, both normally and under `taskpolicy -b`. Write all timings plus `sysctl hw.perflevel0.physicalcpu hw.perflevel1.physicalcpu` to `results/raw/ecore_policy_check.json`.
  - Use this decision rule, and write the decision and the numbers into the JSON. Proceed only if both hold:
    - (a) 1-thread time under the policy is at least 1.3× the normal 1-thread time.
    - (b) Under the policy, throughput at 10 threads is no more than 1.1× throughput at 6 threads, i.e. it saturates at the E-core count.
  - Also check that the policy is inherited through `mpirun`: compare one `taskpolicy -b mpirun -np 2 …` smoke run against the same run without the policy.
  - If the check passes, run `taskpolicy -b env PY=.venv/bin/python CONFIGS="1x1 1x2 1x3 1x4 1x6 2x1 3x1 4x1 6x1 2x3" bash scripts/run_scaling_sweep.sh ivf_sq8 3840 results/raw/scaling_ecore_ivf_sq8.jsonl`.
  - If the check fails, do not run the sweep. Add an entry to `docs/failures.md` following its existing format, stating what was measured and why E-core-only placement could not be confirmed. Add one line to the L-list in `docs/single_machine_limits.md`.

- [ ] D8 prerequisite: confirm that MPI shard ranks are free of torch, so they can run FAISS with more than one OpenMP thread: <!-- MAESTRO:MODEL tier="medium" effort="medium" reason="Already verified once on 2026-10-05; this re-checks it and runs the smoke test. A mistake would show up as a hang or crash rather than a clear error." -->
  - Already verified (2026-10-05): `Encoder` is a dataclass that imports `sentence_transformers` only inside `_lazy_model()`; after importing every module `run_bench_mpi.py` imports and constructing `Encoder(...)`, neither `torch` nor `sentence_transformers` is in `sys.modules`. Only `encoder.resolved_device` loads the model, and only the coordinator calls it (`_run_standalone`, `_run_mpi_coordinator`). Re-run that one-off check; if it still holds, no code change is required.
  - Optional tidy-up: build the encoder only on the coordinator rank in `main()` (near `encoder = Encoder(...)`, ~line 567), so the invariant does not depend on the lazy load. Note that docs/failures.md F2/F4 occurred during the index build, where one process encodes and runs FAISS, not in shard ranks.
  - Run the existing tests that touch the encoder and MPI driver (`pytest -q`), then a 2-shard smoke: `KMP_DUPLICATE_LIB_OK=TRUE HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 mpirun --bind-to none -np 3 .venv/bin/python scripts/run_bench_mpi.py --index-root indexes/scifact/s2 --shards 2 --queries 64 --schedule pipelined --omp-threads 2 --json-out .maestro/playbooks/Initiation/Working/smoke_three_level.jsonl`. Results and recall must match the same run with `--omp-threads 1`.

- [ ] D8: run the three-level experiment (pipeline + MPI shard ranks + OpenMP threads inside each shard rank):
  - Create `scripts/run_three_level.sh`, modelled on `scripts/run_pipeline_speedup.sh` (same env exports, same `--json-out` pattern, fresh output file unless `APPEND=1`). For index roots `indexes/scifact/s4` and `indexes/trec_covid/s4`, it runs MPI mode with `-np 5`, `--schedule pipelined`, 400 queries, and `--omp-threads` T in 1 and 2: 1 coordinator + 4 shard ranks × 2 threads = 9 cores, which does not oversubscribe the 10. Repeat each cell 3 times, alternating the T order between repetitions. Output: `results/raw/three_level.jsonl`.
  - Wrap every `mpirun` in a timeout, because a libomp livelock would otherwise stall the run. macOS has no `timeout`, so use `perl -e 'alarm shift; exec @ARGV' 900 mpirun …`. Afterwards, kill stray ranks with `pkill -f run_bench_mpi.py`. If a run times out or crashes, record a row with `"status": "timeout"` or `"crash"` and the stderr tail instead of dropping it.
  - If trec-covid's coordinator setup (gold index + BM25 corpus) does not fit in memory or exceeds the timeout, keep the scifact results only and record why in `Working/d8_notes.md`.

- [ ] Write one experiment spec per new experiment, following the format of `experiments/E09_strong_scaling.yaml` and the rules in `tests/test_experiment_specs.py`:
  - Specs: `E11_repeated_launches.yaml` (D1), `E12_wait_transfer_split.yaml` (D2), `E13_memory_per_rank.yaml` (D3; measured inside the E11 runs, `depends_on: [E11]`, outputs are the E11 files), `E14_batch_size.yaml` (D4), `E15_work_per_query.yaml` (D5), `E16_efficiency_cores.yaml` (D6, including the policy check step) and `E17_three_levels.yaml` (D8).
  - Each spec has `id`, `title`, `claim`, `tier: full`, `paper_ref`, `steps` with the exact commands used, `outputs` under `results/`, `verify: [python paper/gen_assets.py]` and `notes`.
  - Write every `claim` from the measured data only, with the actual numbers. If D6 was not run, the E16 claim says that E-core-only placement could not be verified, and its outputs list only `results/raw/ecore_policy_check.json`.
  - `paper_ref` may name the §IX subsection that Phase 03 will create (e.g. 'Section IX, batch size'). Phase 03 corrects it.
  - Update `experiments/README.md`'s index of experiments.

- [ ] Add `paper/gen_assets.py` support for E11, E12 and E13, reusing `load_jsonl`, `_write_table`, `_tex_num` and the manifest helpers:
  - `load_scaling_repeated(kind)`, and `table_launch_spread()` writing `paper/tables/launch_spread.tex`. For each kind × mode at p ∈ {1, 4, 10}, list the median T of each launch, the median across launches and the spread (max/min − 1, in %).
  - `table_wait_split()` writing `paper/tables/wait_split.tex`. For each kind at each r, show the rank-averaged wait and transfer time per collective, and the scan time, as a share of the pass.
  - `table_memory()` writing `paper/tables/memory_per_rank.tex`. For each kind at r ∈ {1, 2, 4, 10} (pure MPI) and the 1×10 OpenMP case, show the max and median peak RSS and post-pass RSS per rank in MB, and the sum across ranks labelled as an upper bound (shared file-backed pages are counted once per rank).
  - Register every new table in `write_manifest()` and call it from `main()`.

- [ ] Add `paper/gen_assets.py` support for E14, E15, E16 and E17, reusing the style of `figure_speedup()`:
  - `figure_batch_size()` writing `paper/figures/batch_size.pdf`: speedup at p=4 and p=10 against batch size (log2 x axis) for OpenMP, MPI and hybrid, one panel per kind, with T(1) per batch noted in the caption data.
  - `figure_nprobe()` writing `paper/figures/nprobe_scaling.pdf`: speedup against p for each nprobe value (ideal line included), one panel per kind, plus recall per nprobe.
  - `figure_ecore()` writing `paper/figures/ecore_scaling.pdf` only if `scaling_ecore_ivf_sq8.jsonl` exists. Plot the E-core-only curves next to the all-core curves from E11. If the file is missing, skip it with a printed note, not an error.
  - `table_three_level()` writing `paper/tables/three_level.tex`: QPS, p50 and recall for T=1 vs T=2 per corpus (medians of 3), and any timeout/crash rows reported as such.
  - Register each in `write_manifest()` and call it from `main()`.

- [ ] Verify Phase 2 end to end:
  - Run `.venv/bin/python paper/gen_assets.py`. Every new figure and table must be produced, and the manifest must list all of them.
  - Run `.venv/bin/python -m ruff check src scripts tests paper` and `KMP_DUPLICATE_LIB_OK=TRUE .venv/bin/python -m pytest -q`, including `tests/test_experiment_specs.py` for E11–E17.
  - Check that no pre-existing file in `results/raw/` changed: compare sizes and SHA-256 against `.maestro/playbooks/Initiation/Working/snapshot-before-phase01/raw/` (the snapshot stores `results/raw/` as `raw/`).
  - Write `.maestro/playbooks/Initiation/Working/phase02_result.md` listing each experiment, its output file, row count, wall-clock duration, and the headline numbers that Phase 03 will need, copied from the generated tables. Do not edit `paper/main.tex` in this phase.
