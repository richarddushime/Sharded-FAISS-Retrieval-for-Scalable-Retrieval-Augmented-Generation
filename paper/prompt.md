# Final HPC Report Revision — Conservative Editing and Structural Cleanup

Act as an experienced **High Performance Computing (HPC) professor, technical editor, and IEEE-style report reviewer**.

Revise the latest version of my submitted HPC report, preserving the original report’s content, scope, technical work, results, and overall length as much as possible.

The previous revision expanded the report by approximately eight pages, introduced duplicated explanations, and changed too much of the original work. **Do not repeat this mistake.**

The goal is to produce a concise, technically accurate, well-structured HPC report that addresses the professor’s remarks while removing duplication and improving clarity.

## 1. Preserve the original report

* Use the latest report as the source of truth for the existing implementation, experiments, and results.
* Make targeted edits rather than rewriting the entire report.
* Preserve the original technical contributions, methodology, results, tables, references, and conclusions unless a specific correction is necessary.
* Do not introduce new experiments, implementation claims, results, or technical contributions that are not supported by the report or available code.
* Do not expand the report simply to make it appear more detailed.
* Keep the final report close to the original length. Add only the material required to address the professor’s comments.
* If two versions contain conflicting information, identify the conflict rather than silently choosing or inventing an answer.

**Priority: improve the existing report, not replace it with a new report.**

## 2. Remove duplication and unnecessary content

Review the entire report, especially the sections following **VII. Implementation**, where excessive repetition was introduced.

* Remove duplicated sections, paragraphs, explanations, and conclusions.
* Consolidate overlapping sections into one clear explanation.
* Avoid repeating the architecture, implementation details, experimental setup, and results in multiple places.
* Keep each technical explanation in its most appropriate section and refer to it briefly elsewhere when necessary.
* Remove redundant numerical details that do not support the analysis.
* Do not remove meaningful experimental evidence, essential equations, or results needed to understand the project.
* Remove AI-generated-sounding language, generic filler, inflated claims, repetitive transitions, and unnecessarily elaborate explanations.

Use direct, precise academic language. Prefer a short explanation supported by a figure or equation over several paragraphs saying the same thing.

## 3. Use formal IEEE-style technical language

Edit the wording to follow the conventions of an IEEE-style technical report.

* Use objective, precise, impersonal academic language.
* Avoid conversational expressions, marketing language, exaggerated claims, and vague descriptions.
* Remove expressions such as “on this machine,” “in my machine,” and similar wording that depends on the author’s personal environment.
* Report relevant hardware and software specifications in the experimental setup when they are available.
* Describe experimental conditions in a reproducible and professional manner.
* Do not invent hardware specifications or imply that the results generalize beyond the tested configuration.
* Use consistent technical terminology, acronyms, units, mathematical notation, figure numbering, table numbering, and references.
* Define acronyms at first use.

Do not make the writing unnecessarily complex. The report should remain clear to an HPC course reviewer who may not be familiar with FAISS.

## 4. Reorder the sections for a logical reading flow

Review the existing section order and make only the changes needed to establish a clear progression from the problem to the implementation and evaluation.

The section **“When Should FAISS Be Distributed?” must appear before the profiling section.**

Use the following logical flow where it fits the existing report:

1. Introduction and problem definition
2. FAISS and the sequential retrieval problem
3. Sequential algorithm and computational characteristics
4. Parallelization strategy and task dependencies
5. Implementation
6. Experimental setup and methodology
7. Performance evaluation and discussion
8. When Should FAISS Be Distributed?
9. Limitations
10. Future Work
11. Conclusion
12. Profiling and identification of bottlenecks

Adapt this outline to the existing report rather than forcing unnecessary new sections. Preserve useful existing section titles and numbering where possible. Do not duplicate material to fill the proposed structure.

## 5. Address the professor’s remarks

Address every item below using the smallest effective change to the existing report.

### A. Explain FAISS and define the problem earlier

* Explain that FAISS stands for **Facebook AI Similarity Search**.
* Briefly introduce FAISS, vector similarity search, and the computational problem being solved.
* Explain why the problem is relevant to HPC.
* Introduce the problem in the Introduction or an appropriate early section instead of leaving the reader to discover its formal definition in Section II-A.
* Preserve the existing problem formulation and technical scope.

### B. Explain the sequential algorithm with a figure

The existing textual description is insufficiently clear.

Add a compact flowchart of the sequential algorithm, based on the actual implementation. It should show the relevant stages, such as query input, vector search or similarity computation, Top-K selection, and result output, as applicable.

* Use the actual algorithm and terminology from the report.
* Do not add stages that the implementation does not perform.
* Keep the accompanying explanation brief.
* If an existing figure already communicates the same information, improve or reuse it instead of adding another figure.

### C. Add task dependency and interaction graphs

Address the missing task dependency and interaction graphs.

Use two distinct figures only if both are needed to explain different concepts:

1. **Task dependency graph:** Shows the order of execution and dependencies between computational stages.
2. **Task/process interaction graph:** Shows the communication and coordination between the coordinator, MPI processes, and other components that actually exist in the implementation.

Make the difference between dependencies and communication clear.

Derive both graphs from the actual implementation. Do not present conceptual possibilities as implemented features.

### D. Clarify the parallelization strategy

Explain whether the implementation uses:

* Data parallelism
* Task parallelism
* Pipeline parallelism
* A combination of these approaches

Be explicit about what is actually implemented.

If the workload is partitioned across shards and each shard performs the same retrieval operation, explain how this represents data parallelism.

If pipeline stages are discussed, clarify whether they execute concurrently or merely run sequentially. A sequence of stages is not, by itself, evidence of pipeline parallelism.

If task parallelism was not implemented, state this accurately and briefly. Do not add a new implementation merely to satisfy the terminology.

### E. Clarify MPI and multithreading

MPI is already described, but the intra-process multithreading approach needs clarification.

Explain, based on the code:

* What MPI processes do.
* How the data or workload is partitioned between processes.
* Whether OpenMP or another multithreading mechanism is used.
* Which computations are performed by threads within each process.
* How inter-process communication and intra-process parallelism interact.

Add a compact hybrid architecture figure if the implementation actually combines MPI and OpenMP.

If pure MPI, pure OpenMP, or hybrid execution was not implemented, do not claim otherwise. Clearly distinguish implemented approaches from possible alternatives.

## 6. Improve the HPC performance evaluation

The performance section must be strengthened without inventing or manipulating results.

### A. Show speedup as a curve

Use the existing measurements to plot speedup against the number of processing elements:

[
S(p)=\frac{T_1}{T_p}
]

where (T_1) is the sequential baseline time and (T_p) is the time using (p) processing elements.

* Include the available processing-element counts.
* Add an ideal linear speedup reference where appropriate.
* Use consistent workload sizes and timing definitions.
* Clearly label axes, units, and configurations.
* Include a short interpretation of the observed trend.

If the data needed for a valid curve is missing, identify the missing experiment rather than fabricating data.

### B. Compare MPI, OpenMP, and hybrid approaches where supported

The professor requested a comparison of pure MPI, pure OpenMP, and hybrid solutions, where applicable.

* Check the existing code and results to determine which approaches were actually implemented and measured.
* If comparable results exist, plot their speedup curves against processing elements.
* Ensure that the baseline, workload, and available computational resources are comparable.
* If one or more approaches were not implemented, do not manufacture a comparison or imply that it was performed.
* State the limitation and identify any additional experiment required.

Keep the explanation concise. A figure and a focused discussion are preferable to several paragraphs describing the same numbers.

### C. Explain poor speedup honestly

The professor specifically noted that a speedup close to 1.0 does not demonstrate a significant performance improvement.

Do not hide this result or present it as a success.

Analyze the possible causes supported by the available evidence, including:

* Communication and synchronization overhead
* Serial portions of the workload
* Load imbalance
* MPI or thread-management overhead
* Memory bandwidth limitations
* Workload size
* Coordinator or merge overhead

Distinguish measured evidence from possible explanations. Do not claim that a particular bottleneck was measured if it was not.

Use Amdahl’s Law where it helps explain the results, not as an unrelated theoretical addition.

### D. Improve the interpretation, not just the presentation

The performance section should explain what the measurements demonstrate about this implementation.

Include speedup and, where supported by the available data, parallel efficiency:

[
E(p)=\frac{S(p)}{p}
]

Discuss the trend across processing-element counts. A single speedup number is not sufficient.

Do not add unnecessary metrics or numerical detail merely to make the section longer.

## 7. Use figures for complex concepts

Where a concept is difficult to understand from prose alone, consider using a clear, compact diagram.

Prioritize figures that genuinely improve understanding:

* Sequential algorithm flowchart
* Task dependency graph
* Process interaction or communication graph
* MPI/OpenMP architecture, if applicable
* Speedup versus processing elements
* Comparison of MPI, OpenMP, and hybrid approaches, if valid data exists

Before adding a figure, check whether an existing one can be improved or reused.

Every figure must:

* Have a clear purpose and informative caption.
* Use terminology consistent with the report.
* Be referenced and explained briefly in the text.
* Match the actual implementation or explicitly be labelled as a conceptual illustration.

**Do not add decorative figures, duplicate diagrams, or figures that simply repeat a paragraph.**

## 8. Consolidate limitations 
 clearly discuss all  issues, assumptions and threats to validity

Group the limitations into one concise section.

* Remove limitations repeated elsewhere.
* Group related issues together, such as implementation constraints, experimental limitations, and scalability limitations, only where these categories fit the actual report.
* Explain each important limitation briefly: what it is and how it affects interpretation.
* Preserve limitations that materially affect the validity or generalizability of the results.
* Do not turn limitations into an extended list of speculative problems.

## 9. Limit Future Work to the top three items

Retain only the **three most valuable future-work directions** supported by the project.

Prioritize improvements that follow directly from the implementation and findings. Each item should briefly state the proposed improvement and its expected benefit.

Remove minor suggestions, speculative directions, and items already implemented. Do not introduce a new research agenda.

## 10. Final consistency check

Before finishing, verify that:

* The report's claims match the implementation.
* Figures, equations, tables, and references are numbered consistently.
* There are no duplicated sections or repeated explanations.
* The section order follows a clear logical progression.
* Speedup results use a valid sequential baseline.
* Performance comparisons use consistent experimental conditions.
* Missing experiments are identified rather than invented.
* Limitations are consolidated.
* Future Work contains no more than three items.
* The report has not grown substantially without a clear technical reason.

## 11. Deliverables

Apply the revisions directly to the latest report source files while preserving the original formatting and structure wherever possible.

Provide:

1. The revised report source and any updated figures.
2. A concise summary of the important changes.
3. A short checklist mapping each professor's remark to the section or figure that addresses it.
4. A list of any experiments or results that remain missing and cannot be resolved through editing alone.

Do not produce another long review document or append an additional eight pages of commentary to the report.

### Final instruction

**Be conservative, concise, technically accurate, and evidence-driven.** The goal is a better version of the existing HPC report—not a substantially longer replacement. Address the professor's remarks directly, remove duplication, use figures where they improve understanding, and preserve the integrity of the original implementation and results.
