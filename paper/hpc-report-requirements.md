## Task: Audit the Existing HPC Project Report Against the Course Requirements and edit report.tex

The project has **already been implemented**. Your task is **not to redesign the project, propose a new implementation, or invent missing experiments**.

Instead, carefully inspect the existing project/report and perform a **requirements and compliance check** against the HPC project requirements provided below.

The goal is to determine:

1. Which HPC requirements are already satisfied.
2. Where each requirement is demonstrated in the existing report/project.
3. Which requirements are only partially addressed.
4. Which requirements are currently missing from the report.
5. What **small additions to the report** would make the alignment clearer.
6. Whether the current report adequately demonstrates that this is an HPC parallel/distributed computing project.

### HPC Project Requirements

The project is expected to:

* Focus on parallel and distributed algorithms, approaches, programs, or architectures.
* Address a computationally intensive problem.
* Clearly establish and motivate the problem.
* Include a literature review and identify relevant algorithmic approaches.
* Explain the selected algorithm/approach.
* Profile existing code where applicable and identify important/time-consuming functions.
* Implement the application on a parallel platform.
* Use parallel/distributed technologies such as:

  * multi-core/thread parallelism,
  * MPI,
  * GPU/OpenCL/CUDA,
  * or combinations.
* Document the development/progress.
* Design and perform meaningful performance evaluation experiments.
* Revisit/improve the implementation where appropriate.
* Consider issues such as:

  * communication costs,
  * locality,
  * load balancing,
  * synchronization,
  * vectorization,
  * parallel decomposition,
  * aggregation,
  * etc.
* Produce a detailed final report.

### Required Report Components

Check whether the existing report adequately covers:

1. **Introduction**

   * General introduction
   * Scenario
   * Motivation
   * Existing solutions
   * Proposed solution

2. **Problem Rationale**

   * Problem statement
   * Sequential/baseline solution
   * Algorithms
   * Existing parallel solutions
   * State of the art
   * Related work
   * Background

3. **Decomposition / Partitioning**

4. **Communication**

5. **Aggregation**

6. **Mapping**

7. **Performance Evaluation**

---

# Important: Check the Existing Work, Do Not Invent Work

The project is already implemented.

Therefore:

* Do not suggest that the authors should implement MPI/OpenMP if they already did.
* Do not suggest experiments that are already present as if they have not been done.
* Do not invent profiling results.
* Do not invent scalability results.
* Do not invent hardware configurations.
* Do not claim that an optimization was performed unless the existing material demonstrates it.
* Do not turn future work into completed work.
* Do not modify experimental results.
* Do not add unsupported claims.

If something is missing, say:

> "The project appears to satisfy this requirement, but the report does not make it explicit."

This is different from saying that the project itself does not satisfy the requirement.

---

# Add One Small Section to the Report

After completing the audit, add a concise section to the report titled:

## HPC Project Requirements and Alignment

This should be a **small section**, not a major new chapter.

Its purpose is to explicitly show the instructor how the already-implemented project maps to the course requirements.

Use a concise table such as:

| HPC Requirement                   | Evidence in This Project |
| --------------------------------- | ------------------------ |
| Computationally intensive problem | ...                      |
| Parallel/distributed algorithm    | ...                      |
| Data parallelism                  | ...                      |
| Task parallelism                  | ...                      |
| MPI                               | ...                      |
| OpenMP                            | ...                      |
| Hybrid parallelism                | ...                      |
| Decomposition/partitioning        | ...                      |
| Communication                     | ...                      |
| Aggregation                       | ...                      |
| Mapping                           | ...                      |
| Performance evaluation            | ...                      |
| Profiling/optimization            | ...                      |
| Correctness evaluation            | ...                      |

Only include concepts that are actually demonstrated by the existing implementation/report.

For example, if the project uses MPI and OpenMP, explicitly explain what each one does:

* **MPI:** inter-process/distributed parallelism and communication between shards/ranks.
* **OpenMP:** intra-process/shared-memory parallelism within an MPI rank.
* **Hybrid MPI + OpenMP:** combination of distributed and shared-memory parallelism.

If task parallelism or pipeline parallelism is actually implemented, explain it briefly. If it is only conceptual or planned, do not present it as implemented.

---

# Specifically Audit the FAISS Project

For this project, pay particular attention to whether the report clearly explains:

### 1. Why vector retrieval is computationally demanding

Explain whether the report establishes the computational motivation for FAISS and distributed/sharded retrieval.

### 2. Baseline

Check whether there is a clear centralized/sequential or single-index FAISS baseline against which the distributed implementation is evaluated.

### 3. Sharding

Check whether the report clearly explains:

* how the corpus is partitioned,
* what each shard contains,
* how queries reach shards,
* how local search is performed,
* how local results are combined.

### 4. MPI

Check whether the report clearly identifies:

* MPI ranks,
* MPI communication,
* query distribution,
* result collection,
* synchronization/collectives where relevant.

### 5. OpenMP

Check whether the report explains the role of OpenMP and intra-rank parallelism.

### 6. Aggregation

Check whether the global top-k result construction is clearly explained.

### 7. Performance

Check whether the report evaluates relevant metrics such as:

* latency,
* throughput,
* recall@k,
* speedup,
* efficiency,
* communication overhead,
* scalability,
* tail latency where applicable.

### 8. Correctness

Check whether the report adequately documents the discovered correctness problems and their fixes, particularly distributed communication/protocol issues.

### 9. Measurement correctness

Check whether the report distinguishes actual retrieval runtime from evaluation-only operations such as recall computation, validation, logging, or other benchmarking overhead.

### 10. Practical conclusion

Check whether the experiments ultimately help answer:

> **When should a practitioner use a centralized FAISS index versus a sharded/distributed FAISS architecture?**

This should become one of the main conclusions of the study if the existing experiments support it.

---

# Type 1 / Type 2 Classification

The course distinguishes between:

**Type 1 — Parallelization Project**

* Existing algorithm/program
* Focus on parallelization
* MPI/OpenMP or similar
* Data/task parallelism

**Type 2 — Research-Oriented Project**

* New approaches/methodologies/tools/technologies/application domains
* Research-oriented investigation of parallel/distributed computing

Determine which classification best describes the **already completed project**.

If it legitimately has characteristics of both, state that clearly.

Do not force the project into one category if the evidence supports both.

---

# Final Output of the Audit

After reviewing the report, provide the following:

## A. Overall HPC Compliance

Give an overall assessment such as:

* Strongly satisfies
* Satisfies with minor documentation gaps
* Partially satisfies
* Significant gaps

Explain briefly why.

## B. Requirement-by-Requirement Audit

Use:

| Requirement            | Status     | Evidence | Recommended Report Addition |
| ---------------------- | ---------- | -------- | --------------------------- |
| Computational problem  | ✅ / ⚠️ / ❌ | ...      | ...                         |
| Literature review      | ...        | ...      | ...                         |
| Parallel algorithm     | ...        | ...      | ...                         |
| Decomposition          | ...        | ...      | ...                         |
| Communication          | ...        | ...      | ...                         |
| Aggregation            | ...        | ...      | ...                         |
| Mapping                | ...        | ...      | ...                         |
| MPI                    | ...        | ...      | ...                         |
| OpenMP                 | ...        | ...      | ...                         |
| Performance evaluation | ...        | ...      | ...                         |
| Profiling/optimization | ...        | ...      | ...                         |
| Correctness            | ...        | ...      | ...                         |

Use:

* ✅ = clearly satisfied
* ⚠️ = satisfied by the implementation but insufficiently documented
* ❌ = genuinely missing

## C. Missing Documentation Only

Separate genuine project gaps from **documentation gaps**.

This distinction is very important.

For example:

> MPI + OpenMP is implemented and evaluated, but the report does not explicitly describe it as hybrid parallelism.

This should be classified as a **documentation gap**, not an implementation gap.

## D. Minimal Changes Required

Provide the smallest set of additions needed to make the report clearly compliant.

Prioritize **small textual/structural improvements** over adding new experiments.

Only recommend a new experiment if an important HPC requirement genuinely cannot be demonstrated from the existing implementation and results.

## E. Insert the Final "HPC Project Requirements and Alignment" Section

Finally, produce the polished, concise section that can be inserted directly into the existing report.

It should reference the **actual implemented project**, not hypothetical work.

The section should make it immediately clear to the instructor:

> **What was required → what was implemented → where it appears in the project.**

Do not rewrite the entire report unless explicitly requested. The primary task is an **audit and a small alignment section**, not a full rewrite.
