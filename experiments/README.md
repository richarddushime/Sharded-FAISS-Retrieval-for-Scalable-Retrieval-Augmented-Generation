# Experiments

One YAML file per claim. Each spec names the claim, the commands that test it,
what a passing outcome looks like, where it appears in the paper, and which
results files it produces. The point is that a reviewer can go from a sentence
in the paper to a runnable command without reading the source.

`tests/test_experiment_specs.py` validates these files on every commit: required
fields present, tiers recognised, ids unique, dependencies resolvable, declared
outputs under `results/`, and — the check that earns the suite its place — every
referenced script actually exists. A manifest that points at a deleted script is
worse than no manifest, because it looks like a reproduction path.

## Index

| Spec | Claim | Tier |
|---|---|---|
| [E01](E01_correctness.yaml) | Sharding is lossless | smoke |
| [E02](E02_shard_scaling.yaml) | Recall and throughput vs. shard count | full |
| [E03](E03_task_parallel_overlap.yaml) | Task-parallel pipeline speedup vs. sequential | full |
| [E04](E04_wan_rtt.yaml) | Network RTT sensitivity (recovering β) | full |
| [E05](E05_straggler_timeout.yaml) | Straggler timeout: tail latency vs. recall | full |
| [E06](E06_index_ablation.yaml) | Index-family ablation | full |
| [E07](E07_rerank_ablation.yaml) | BM25 rerank ablation | smoke |
| [E08](E08_corpus_scale.yaml) | Shard sweep at two corpus scales | full |
| [E09](E09_strong_scaling.yaml) | Strong scaling: pure OpenMP, pure MPI, hybrid | full |
| [E10](E10_memory_bandwidth.yaml) | Aggregate memory bandwidth of one machine | full |

## Tiers

- **smoke** — offline, no corpus download, no embedding model, seconds to run.
  These are the claims CI verifies on every push. `bash scripts/reproduce_all.sh smoke`
  runs all of them.
- **full** — needs a real corpus, built indexes, and in some cases `mpirun` or
  root access for `tc/netem`. Machine-dependent by nature: absolute timings will
  differ from the committed values, and that is expected.
  `bash scripts/reproduce_all.sh full` drives E01–E03.

Where a claim can be checked both ways, it is. E01's synthetic step proves exact
sharded/unsharded equivalence in milliseconds without a model; its full step
re-checks the same property against real embeddings and the on-disk shard
layout. The two are complementary, not redundant — the fast one runs constantly,
the slow one exercises the paths the fast one stubs out.

## Schema

```yaml
id:          E0N                        # matches the filename prefix
title:       short human-readable name
claim:       what this experiment establishes, stated as a testable assertion
tier:        smoke | full
paper_ref:   section, figure or table in paper/main.tex
depends_on:  [E0M, ...]                 # experiments whose outputs this needs
requires:    free text, when there is a hard environment prerequisite
setup:       [commands run once before the steps]
steps:
  - name:    what this step does
    tier:    optional per-step override of the experiment tier
    run:     the command
    expect:  what a passing run looks like
outputs:     [paths under results/ this produces]
verify:      [commands that check the outputs]
notes:       caveats, limitations, things a reader would otherwise misread
```

## Adding one

1. Copy the closest existing spec and renumber it.
2. Write `claim` first — as an assertion that could be false. If you cannot
   phrase it that way, it is a demo, not an experiment.
3. Point `outputs` at `results/raw/`, never at a scratch path.
4. Run `pytest tests/test_experiment_specs.py` before committing.
5. Add the row to the table above and to the claims table in
   [ARTIFACT.md](../ARTIFACT.md).
