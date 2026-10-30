*This is a simulated review written from the perspective of an HPC course instructor. It can't predict what Prof. Distefano will actually say, but it reflects the questions a typical HPC examiner would raise.*

---

**Review of "Sharded FAISS Retrieval for Scalable Retrieval-Augmented Generation" (revised version)**

**Overall assessment**

The revision addresses the remarks from the first round:
- FAISS and the problem are introduced early.
- The sequential algorithm has a flowchart.
- The task dependency and task interaction graphs are present and correctly distinguished.
- Task parallelism, MPI and multithreading are explained.
- Speedup and efficiency curves compare pure MPI, pure OpenMP and hybrid execution, with commentary on the trend.

The report also handles negative results honestly. Bounding the 1.06× end-to-end result with Amdahl's law and measuring the memory-bandwidth ceiling separately are good HPC practice.

My main concerns are about how much of the parallel work is the student's own, and about what the speedup results show.

**Strengths**
1. **Sound strong-scaling methodology.** The two-phase IVF decomposition keeps the total work and the result constant across rank counts, so T(1)/T(p) is a valid speedup. It is also checked against the sequential search. Many student projects get this wrong.
2. **The trends are explained, not just reported.** The bandwidth probe, the dip at p = 5 when efficiency cores join, the time ranks spend waiting in collectives, and the Karp–Flatt values together give a coherent account of *why* the curves flatten.
3. **The 1.0× question is answered directly.** The encoder takes 89% of query time, so neither the pipeline bound nor Amdahl's law allows more than about 1.12×. The report doesn't hide the poor end-to-end number.
4. **Good attention to measurement validity:** warm-up, a real sequential baseline, repetitions, and a correct description of the collective/point-to-point mismatch.
5. **Reproducible:** scripts, raw data, and figures generated from the data.

**Weaknesses and required clarifications**
1. **How much of the parallel code is yours?** The OpenMP level is FAISS's internal thread pool, which you configure but did not write. The pipeline uses Python threads limited by the interpreter lock. Your own parallel code is the MPI orchestration, the two-phase decomposition and the pipeline. In the exam, be ready to say clearly what you implemented and what the library provides. A small parallel section you wrote yourself, for example the vectorised merge or partition handling with explicit threads, would strengthen this point.
2. **Weak scaling is missing.** Only strong scaling is measured. A weak-scaling experiment (queries or corpus growing with p) is standard in HPC evaluation and *is* feasible on your laptop. It would also show whether the bandwidth wall depends on problem size. This is the most valuable experiment you could still add.
3. **The headline speedup comes from the slower configuration.** 5.3× is for IVF-SQ8, which takes longer in absolute time than IVF-Flat in every configuration. For the configuration that matters, the speedup is 2.4× and efficiency is about 0.24 at p = 10. Lead with time to solution, and present speedup as the explanation of why.
4. **The obvious fix for the bottleneck wasn't attempted.** With 89% of the time in the encoder, the HPC answer is to parallelise or replicate the encoder (data parallelism over queries, for example CPU encoders in MPI ranks, even at lower efficiency). The pipeline is correct but optimises the wrong place. Explain why encoder parallelism wasn't attempted, or show even a small experiment.
5. **Load balancing.** Static division on mixed fast and slow cores explains the p = 5 dip, but no remedy was tried, such as uneven shard sizes or dynamic distribution of query blocks. That is exactly the "revisit and improve" step of the project workflow.
6. **Communication analysis is only qualitative.** A simple latency–bandwidth (α–β) model of the collectives, fitted with a small microbenchmark, would turn "waiting dominates" into a quantitative argument.
7. **Roofline.** It is cited but not plotted. One roofline figure with the three index types (arithmetic intensity against measured GFLOP/s or GB/s) would summarise Section IX-B better than the prose. The "several operations per byte" claim for SQ8 should be quantified.
8. **Statistics.** Medians of 3–5 runs with min–max bars are acceptable for a course project, but say so as a limitation (you do) and avoid conclusions from differences smaller than the spread, for example in the 2×2 hybrid results.
9. **Structure.** The correctness section is long compared with the analysis of parallel performance. Parts of the RAG and BM25 background could be shortened in favour of item 2 or item 7. Placing Profiling after the Conclusion is unusual; it would read better before the Performance Evaluation or as an appendix.
10. **Self-retrieval queries.** Sampling queries from the corpus inflates recall. This is acceptable for performance work, and it is stated in the limitations, but it is a weakness if recall is claimed against the proposal's target.

**Questions to prepare for the oral exam**
- Amdahl's law against Gustafson's law: what would weak scaling show for your kernel?
- Interpret e(10) = 0.35 for IVF-Flat compared with 0.10 for SQ8. Why isn't it a serial fraction?
- Why does pure MPI do worse than OpenMP on one node, and what would change on a cluster with one rank per node?
- Prove that the two-phase allgather selects the same cells as the sequential coarse search.
- What does MPI_THREAD_FUNNELED guarantee, and why is your use safe?
- What happens if one rank calls `comm.gather()` while rank 0 posts `irecv`? Why is a run that completes not evidence of correctness?
- How would you pin threads on Linux (`--bind-to core`, `OMP_PROC_BIND`, NUMA), and what would you expect to change?
- Why is IVF-Flat memory-bound? Work out its arithmetic intensity on the board.
- Isoefficiency: how must the problem grow with p to keep efficiency constant?

**Indicative evaluation**

The project meets the course requirements: it combines data and task parallelism with MPI and OpenMP, follows the report template, and includes profiling and a performance evaluation with honest analysis. In its current form I would place it in the **good-to-very-good** range. Moving to excellent would need at least one of:
- a weak-scaling experiment;
- an attempt to parallelise the encoder;
- an implemented improvement (load balancing or a roofline-guided change) with before/after measurements.

**Recommended actions before submission, in priority order**
1. Add a weak-scaling experiment. It's small, about half a page.
2. State explicitly in Section III-G which parallel code you wrote and which the library provides.
3. Either add a minimal encoder-parallelism experiment or explain why it wasn't done.
4. Optionally, add a roofline figure in place of some prose.
5. Prepare a 5-minute live demo, as the handout requires.

---
