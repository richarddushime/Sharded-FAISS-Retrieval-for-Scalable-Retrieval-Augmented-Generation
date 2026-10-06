# Phase 03: SHOULD-Fix Analysis and Report Write-Ups

This phase turns the Phase 01 corrections and the Phase 02 measurements into the analysis an HPC examiner expects:
- error bars that span independent launches, with every headline number recomputed from them
- a compute / communication / merge breakdown for all three index types
- a cost model fitted to the kernel, replacing the empty 'Scaling model' section
- an end-to-end Amdahl plot that answers the professor's '1.0× is not significant' remark directly
- an MPI + OpenMP kernel layout figure that says plainly the OpenMP code is FAISS's own
- a memory section (calculated and measured) and the complete experimental setup
- an explanation of the IVF-Flat MPI drop from p=6 to p=10
- the batch, nprobe, E-core and three-level results written into §IX

Every number written here must come from `results/raw/` through `paper/gen_assets.py`, or from a snippet whose output is pasted into the task notes. If a result contradicts the current text, the text changes. Never run `git commit`, `git stash`, `git checkout`, `git reset` or create branches. Never modify existing files in `results/raw/`. Read `.maestro/playbooks/Initiation/Working/phase02_result.md` first; it lists what Phase 02 produced. Code comments follow the repo style: explain why, not what.

## Tasks

- [ ] Switch the strong-scaling figure, the T(p) figure and the scaling table to the three-launch data from E11:
  - In `paper/gen_assets.py`, make `figure_speedup()`, `figure_time_to_solution()` and `table_scaling()` read `results/raw/scaling_repeated_<kind>.jsonl` through `load_scaling_repeated()`.
  - The plotted value is the median of the per-launch median T(p). Speedup is T(1)/T(p) using the same aggregation. Error bars show the min–max of the per-launch medians, which is launch-to-launch spread and so wider and more honest than the within-launch spread.
  - Keep the original `scaling_<kind>.jsonl` files in the manifest as cited provenance if any table still uses them; otherwise drop them from the manifest entries of these figures.
  - Keep the efficiency row/panel and the Karp–Flatt values computed from the new aggregation.
  - Run `.venv/bin/python paper/gen_assets.py` and save the new headline values to `.maestro/playbooks/Initiation/Working/phase03_headlines.md`: speedup and T at p=4 and p=10 for each kind × mode, the fastest configuration overall, and the efficiency at p=4 and p=10.

- [ ] Propagate the new headline numbers through the report and the experiment specs: <!-- MAESTRO:MODEL tier="medium" effort="high" reason="Mechanical in principle, but a single stale number left in the abstract or conclusion is exactly what an examiner notices. It needs an exhaustive, careful sweep." -->
  - Using `Working/phase03_headlines.md`, grep `paper/main.tex` for every occurrence of the old strong-scaling numbers (e.g. `5.3`, `5.28`, `5.2`, `5.15`, `3.6`, `3.64`, `2.4`, `2.3`, `3.4`, `86\%`, `53\%`, `0.142`, `0.285`, `0.34`, `1.51`), plus the time-to-solution numbers Phase 01 added (`4.4`, `2.0\times`, `1.5`--`4.4`, `0.44`, `7.6\%`, `6.2\%`, `8.1`, `3.8`, `8\%` bandwidth agreement, and the `Principal findings` paragraph of the introduction). Update each one to the three-launch value, including the abstract, introduction, §IX, the 'When Should FAISS Be Distributed?' section, Limitations and Conclusion.
  - Rewrite the 'Repetitions' paragraph in the experimental setup. Each strong-scaling configuration now has three independent launches, with one warm-up and five timed passes in each. The reported value is the median of the per-launch medians, and the error bars span the launches. Keep stating which experiments are still single runs: the D2 split, the transport comparison and the bandwidth probe.
  - Update the `claim` of `experiments/E09_strong_scaling.yaml` so it matches. Correct `paper_ref` in E09 and E11–E17 to the final section titles.
  - If any qualitative statement no longer holds with the new data (e.g. 'OpenMP ≥ hybrid ≥ MPI beyond p=4', 'near-linear up to the 4 performance cores'), rewrite it to match the data.

- [ ] Add the compute / communication / merge breakdown for all three index types:
  - In `paper/gen_assets.py`, add `figure_phase_breakdown()` writing `paper/figures/phase_breakdown.pdf`. Draw stacked bars per p (pure MPI and hybrid) for `ivf_flat`, `ivf_sq8` and `flat`. Take compute (coarse + scan) from E11 `phases_median_pass_s`. Split communication into waiting and transfer using the E12 `wait_*` shares, applied as fractions of the E11 collective time, and state this method in the caption. Show the coordinator merge as its own segment. Register it in the manifest.
  - In `paper/main.tex`, replace or extend the single-case communication figure (Fig. 9b area; search `sec:comm` and the communication/computation subsection) with the new figure and `tables/wait_split.tex`.
  - Rewrite 'Communication and computation interaction' to answer, with numbers, whether adding processing elements cuts compute by more than the communication and synchronisation they add, at each r for each kind. Say which component dominates the MPI plateau: waiting for the slowest rank, or transfer.
  - Bring in the batch-size result (E14, `figures/batch_size.pdf`) as the test of whether per-batch synchronisation causes the plateau. State what the data shows, including if it shows no effect.

- [ ] Replace the empty 'Scaling model' subsection with a cost model fitted to the kernel: <!-- MAESTRO:MODEL tier="high" effort="high" reason="Choosing a model that is physically justified by this heterogeneous, bandwidth-bound machine, fitting it honestly and reporting its residuals is the most analytical task in the playbook." -->
  - Design a small per-pass model from the measured phases, for example `T(r,t) = T_serial + W / (C_eff(p) · min(1, B(p)/B_req)) + T_comm(r)`:
    - `T_serial` is the coordinator merge plus fixed costs.
    - `C_eff(p)` counts performance cores as 1 and efficiency cores as a relative speed measured from E16 if it ran, or fitted as one parameter if it did not.
    - `B(p)` comes from `results/raw/bandwidth_probe.jsonl`.
    - `T_comm(r)` is fitted to the measured collective times.
    - A simpler model is acceptable if it fits as well. Prefer the fewest parameters that explain the data.
  - Implement the fit in a small function in `paper/gen_assets.py` or `src/sharded_faiss/` (check first whether `src/sharded_faiss/` already has a scaling-law module, and reuse its fit utilities). Write `paper/tables/cost_model.tex` with the fitted parameters per kind, the residuals (max and RMS relative error over all E11 points), and the predicted S(p) for p up to 10. Overlay the model curves on the T(p) figure, or add a small panel.
  - Add a regression test in `tests/` that recomputes the fit from `results/raw/` and compares it with the committed table values, in the style of `test_committed_fit_still_reproduces_from_raw` in `tests/test_results_integrity.py`.
  - Rewrite `\subsection{Scaling model}` (`\label{sec:scalability}`) around this model: equations, which part of the application each term stands for, the fit quality, and what it predicts and does not predict.
  - Move the old QPS model (α log S + β·RTT + γ, β=0 by construction) to one sentence in Limitations. Do not delete `fit_scaling_law` from `scripts/run_bench.py`, because existing tests use it.

- [ ] Add the end-to-end Amdahl figure for the serving pipeline:
  - In `paper/gen_assets.py`, add `figure_end_to_end_amdahl()` writing `paper/figures/end_to_end_amdahl.pdf`. Take the encoder fraction f_enc from the standalone sequential rows of `results/raw/pipeline_speedup.jsonl`: median `encode_ms_avg` over the sum of the stage `*_ms_avg` (0.892; the MPI rows give 0.84, so state which one the curve uses). Plot S = 1 / (f_enc + (1 − f_enc)/s) against the speedup s of the non-encoder stages, with the asymptote 1/f_enc.
  - Mark the measured points as distinct markers: standalone pipelined vs sequential (1.055), MPI pipelined vs MPI sequential (0.966), MPI sequential vs standalone sequential (0.902), MPI pipelined vs standalone sequential (0.871), and the E17 three-level runs if they completed. All are ratios of median `wall_s`; never use the `pipeline_speedup` field (Σstages/wall). Place each point at its effective non-encoder speedup s_eff = (1 − f_enc) / (1/S − f_enc), and state this in the caption; points with S < 1 have s_eff < 1, so use a log x axis that extends below 1.
  - Add a second, clearly labelled *model-only* curve for k replicated encoders (f_enc/k). Do not plot any measured point for it, because D7 was not run.
  - Insert the figure in `\label{sec:pipespeedup}`. Add a short paragraph that maps the Amdahl terms to the real application:
    - the serial part is the single GPU encoder at f_enc of query time
    - the parallel part is search, merge and rerank
  - Explain in that paragraph why the measured 1.06× sits just below the bound, and why MPI makes it worse (0.97×, collective cost on a tiny search).
  - State that raising the end-to-end speedup needs more encoder throughput, not more search cores.

- [ ] Add an MPI + OpenMP kernel layout figure and say plainly where the OpenMP code lives:
  - Verify with `grep -rn "pragma omp\|prange\|numba" src scripts` that the project has no OpenMP code of its own. Record the faiss settings the project controls: `faiss.omp_set_num_threads`, `parallel_mode`, `distance_compute_blas_threshold`, and the batch size (cite the `scripts/run_scaling.py` lines).
  - Check the meaning of the `parallel_mode` value used, from the installed faiss Python docstrings (`help(faiss.IndexIVF)` / `faiss.IndexIVF.parallel_mode`) or the FAISS source headers if available. Describe only what can be verified. If the meaning cannot be confirmed locally, state the setting without interpreting it.
  - Draw a TikZ figure in `paper/main.tex`, matching the style of the existing graph figures, in §III-G (`\label{sec:hybrid}`). Show r rank boxes, each holding its centroid slice and its share of the inverted lists, plus a replicated query batch. Show the collective sequence Bcast → coarse search on slice → Allgather of candidate cells → `search_preassigned` → Gather → merge on rank 0. Inside each rank box, show t OpenMP threads splitting the nq queries of the batch, all reading the same shard.
  - Add a sentence explaining that the OpenMP parallel region is inside FAISS (libomp bundled with the wheel), and that the project sets the thread count, batch size and parallel mode. State whether threads share the rank's shard (they do) and that the hybrid is genuine MPI + OpenMP.

- [ ] Write the memory and workload subsection:
  - Calculated, from `n_docs`, `dim` and the code (cite lines):
    - full-precision vectors N·d·4 B (expected ≈263 MB for trec-covid) and SQ8 codes N·d B (≈66 MB), divided N/r per rank
    - the centroid table every rank rebuilds in full (nlist·d·4 B, ≈2.5 MB, `scripts/run_scaling.py` around line 177)
    - document ids per rank
    - the query batch replicated to every rank (batch·d·4 B per batch)
    - the Allgather/Gather buffers
    - BM25 index growth with N on the serving path
  - Measured: summarize `tables/memory_per_rank.tex` from E13. Compare the measured RSS per rank with the calculated data size, and name the dominant non-data part (Python/FAISS/MPI runtime footprint) from the measurement. Two caveats must be stated: the peak (`ru_maxrss`) includes the one-off read of the full memory-mapped 251 MB vector file that every rank performs while building its shard, so it does not fall as N/r (use the post-pass RSS for the per-rank data comparison); and file-backed pages are shared between ranks, so a sum across ranks is an upper bound. Do not speculate beyond the measurement.
  - Per thread: threads share the rank's memory, so the OpenMP decomposition adds no data replication. Say so explicitly.
  - Workload size: judge from the numbers whether 171,332 × 384 vectors is large enough for meaningful scaling. It exceeds the cache hierarchy and is bandwidth-bound for Flat, but the per-query search work is small next to the encoder on the serving path.
  - Add it as a subsection of Performance Evaluation, or of Mapping, wherever the report's flow fits best. Include `tables/memory_per_rank.tex`.

- [ ] Complete the experimental setup details with values collected from this machine:
  - Collect into `.maestro/playbooks/Initiation/Working/setup_facts.txt`:
    - `sw_vers`
    - `sysctl -n machdep.cpu.brand_string hw.model hw.memsize hw.perflevel0.physicalcpu hw.perflevel1.physicalcpu`
    - `.venv/bin/python --version`
    - the versions of faiss, mpi4py, numpy, torch and sentence-transformers
    - `faiss.get_compile_options()`
    - `mpirun --version`
    - the path of the libomp shipped in the faiss wheel (`find .venv -name "libomp*"`)
    - the `pdflatex` version
  - Rewrite `\subsection{Experimental setup}`. Cover the hardware (CPU model, 4P+6E cores, RAM) and the OS. Cover the software: Python, faiss as a prebuilt wheel with its compile options (no project code is compiled, so there are no compiler flags of the project's own), MPI implementation and version, mpi4py, and the OpenMP runtime bundled with the wheel. Cover the configuration:
    - OMP_NUM_THREADS per rank
    - `--bind-to none`, with no pinning because binding is unsupported on macOS
    - the static split of queries over threads, if verified in the previous task
    - the encoder device
  - Then describe the method: dataset sizes, number of queries, batch size, k, m, nlist and nprobe (all taken from the result rows, not from memory), warm-up, repetitions, the `time.perf_counter` timing around a barrier-aligned pass, and the baseline definition (T(1) = the same two-phase kernel at r=1, t=1, which is the sequential algorithm, not a separate code path).

- [ ] Explain the IVF-Flat pure-MPI drop from p=6 to p=10, using only measured evidence:
  - From E11 (all three launches), E12 and `compute_s_by_rank`, tabulate for IVF-Flat pure MPI at r = 4, 6, 8, 10: wall time, max/median compute across ranks (load imbalance), the wait share, the transfer share, and the bandwidth-probe ratio at that process count. Add the E16 E-core data if available.
  - Write a short paragraph in §IX attributing the drop to the components that grow in the data (e.g. waiting for slower efficiency-core ranks, shared bandwidth). If the three launches disagree about the drop itself, report that instead of an explanation.

- [ ] Write the remaining new experiments into §IX and update the parts of the report they affect:
  - Work per query (E15, `figures/nprobe_scaling.pdf`): state whether more work per query improves speedup and efficiency, with numbers, and relate this to the compute-to-bandwidth ratio.
  - Efficiency cores (E16): if it ran, include `figures/ecore_scaling.pdf` and quantify E-core vs P-core per-core speed. If it did not, add one sentence citing the failed policy check and `docs/failures.md`.
  - Three levels at once (E17, `tables/three_level.tex`): report what happened, including timeouts or crashes. Update the 'parallelism levels per experiment' table from Phase 01 with a row for this run, and correct the captions of Figs. 2, 3 and 5 accordingly.
  - Update Limitations / Future Work: remove items that are now done (repeated launches, per-rank memory, wait/transfer split, all three levels together if it worked). Keep replicated encoders, multi-node runs, the network-delay sweep, real BEIR queries and two-phase search in the serving path as future work.

- [ ] Rebuild and verify Phase 3:
  - Run `.venv/bin/python paper/gen_assets.py`, `make paper`, `.venv/bin/python -m ruff check src scripts tests paper` and `KMP_DUPLICATE_LIB_OK=TRUE .venv/bin/python -m pytest -q`.
  - Fix any new undefined reference, missing figure, overfull box or failing test.
  - Append to `.maestro/playbooks/Initiation/Working/phase03_result.md` the SHOULD items (B7, B8, B9, B11, B12, figures C2–C4, D1 error bars), each with the section/figure/table label where it is now addressed.
