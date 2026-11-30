# Tests

The offline verification tier. Everything here runs without a network
connection or an embedding model, in about a second.

```bash
make test            # or: pytest
pytest -q tests/test_sharded_equivalence.py
```

## What each module covers

| Module | Covers |
|---|---|
| `test_sharded_equivalence.py` | **Claim C1**: sharded top-k is identical to unsharded top-k for exact indexes with `M >= k`, across S ∈ {1,2,4,8} and any merge-thread count |
| `test_merge_topk.py` | Stage 3 against an exhaustive reference; FAISS `-1` padding; ragged inputs; thread-count invariance |
| `test_bm25.py` | **Claim C7**: Stage 4 reorders candidates, IDF discriminates, length normalisation applies, the exact non-negative (Lucene) IDF variant |
| `test_index_and_search.py` | FAISS wrappers: Flat exactness vs. NumPy, `nlist` clamping, id-map round-trip, save/load fidelity |
| `test_partition.py` | Shard assignment is deterministic, balanced, and a disjoint cover |
| `test_topology_and_metrics.py` | Coordinator/shard role split; overlap-savings arithmetic; stage breakdown reconciles with `sequential_sum` |
| `test_scaling_law.py` | The fitter recovers known α/β/γ, and reports β = 0 rather than inventing one from a single RTT condition |
| `test_results_integrity.py` | Committed results are self-describing and still reproduce the committed fit and figure manifest |
| `test_experiment_specs.py` | `experiments/*.yaml` are well-formed and reference files that exist |
| `test_dashboard_metrics.py` | The dashboard's metrics match `paper/gen_assets.py`; its `mpiexec` runner returns a valid trace (skipped without `mpiexec`) |
| `test_dashboard_walkthrough.py` | The in-process walkthrough reproduces a recorded `mpiexec -n 4` run of the simulation script |

## Conventions

**No network, no models.** Embeddings are seeded random unit vectors from
`conftest.unit_vectors`. Checks that need a real corpus belong in the experiment
tier (`experiments/`, `scripts/reproduce_all.sh`).

**Assert behaviour, not timings.** Wall-clock assertions are flaky under CI
load. `test_topology_and_metrics.py` checks the overlap *arithmetic* on injected
stage times; whether overlap actually occurs on a given machine is measured by
E03, not asserted here.

**Exact comparisons.** The equivalence tests use Flat indexes so the claim can
be strict equality rather than a tolerance. Approximate index behaviour is
measured in E06 instead of being tested against a fixed threshold.

A `@pytest.mark.slow` marker is registered in `pyproject.toml` for tests that
would need a corpus or a model; no test uses it yet, and CI runs plain `pytest`.
