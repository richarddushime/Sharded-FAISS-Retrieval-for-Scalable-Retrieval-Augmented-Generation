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

The list of specs, with the claim each one tests and how to check it, is the claims table in
[ARTIFACT.md](../ARTIFACT.md#claims).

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
5. Add a row to the claims table in [ARTIFACT.md](../ARTIFACT.md#claims).
