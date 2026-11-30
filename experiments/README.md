# Experiments

One YAML file per claim. Each spec names the claim, the commands that test it,
what a passing outcome looks like, where it appears in the paper, and which
results files it produces, so a reviewer can go from a sentence in the paper to
a runnable command without reading the source.

`tests/test_experiment_specs.py` validates these files on every push: required
fields present, tiers recognised, ids unique, dependencies resolvable, declared
outputs under `results/`, and every referenced script present.

The list of specs, with the claim each one tests and how to check it, is the claims table in
[ARTIFACT.md](../ARTIFACT.md#claims).

## Tiers

- **smoke**: offline, no corpus download, no embedding model, seconds to run.
  CI checks these claims on every push. `bash scripts/reproduce_all.sh smoke`
  runs all of them.
- **full**: needs a real corpus, built indexes, and in some cases `mpirun` or
  root access for `tc/netem`. Absolute timings differ from machine to machine.
  `bash scripts/reproduce_all.sh full` runs E01, E02, E03 and E07.

E01 is checked both ways. Its synthetic step tests exact sharded/unsharded
equivalence in milliseconds without a model; its full step tests the same
property on real embeddings and the on-disk shard layout, which the synthetic
step does not touch.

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
2. Write `claim` first, as an assertion that a run could show to be false.
3. Point `outputs` at `results/raw/`, never at a scratch path.
4. Run `pytest tests/test_experiment_specs.py` before committing.
5. Add a row to the claims table in [ARTIFACT.md](../ARTIFACT.md#claims).
