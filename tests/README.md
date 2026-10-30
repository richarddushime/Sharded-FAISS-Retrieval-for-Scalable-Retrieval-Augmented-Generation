# Tests

The offline verification tier. Everything here runs without a network
connection, without an embedding model, and in well under a second — which is
what makes it usable as a commit gate and as the first thing a reviewer runs.

```bash
make test            # or: pytest
pytest -q tests/test_sharded_equivalence.py
```

## What each module covers

| Module | Covers |
|---|---|
| `test_sharded_equivalence.py` | **Claim C1**: sharded top-k is identical to unsharded top-k for exact indexes with `M >= k`, across S ∈ {1,2,4,8} and any merge-thread count |
| `test_merge_topk.py` | Stage 3 against an exhaustive reference; FAISS `-1` padding; ragged inputs; thread-count invariance |
| `test_bm25.py` | **Claim C7**: Stage 4 genuinely reorders, IDF discriminates, length normalisation applies, the exact non-negative (Lucene) IDF variant |
| `test_index_and_search.py` | FAISS wrappers: Flat exactness vs. NumPy, `nlist` clamping, id-map round-trip, save/load fidelity |
| `test_partition.py` | Shard assignment is deterministic, balanced, and a disjoint cover |
| `test_topology_and_metrics.py` | Coordinator/shard role split; overlap-savings arithmetic; stage breakdown reconciles with `sequential_sum` |
| `test_scaling_law.py` | The fitter recovers known α/β/γ, and reports β = 0 rather than inventing one from a single RTT condition |
| `test_results_integrity.py` | Committed results are self-describing and still reproduce the committed fit and figure manifest |
| `test_experiment_specs.py` | `experiments/*.yaml` are well-formed and reference files that exist |

## Conventions

**No network, no models.** Embeddings are seeded random unit vectors from
`conftest.unit_vectors`. Anything that genuinely needs a real corpus belongs in
the experiment tier (`experiments/`, `scripts/reproduce_all.sh`), not here — a
suite that downloads a few hundred megabytes is a suite nobody runs.

**Assert behaviour, not timings.** Wall-clock assertions are flaky under CI
load. `test_topology_and_metrics.py` checks the overlap *arithmetic* on injected
stage times; whether overlap actually occurs on a given machine is measured by
E03, not asserted here.

**Exactness where exactness is available.** The equivalence tests use Flat
indexes so the claim can be strict equality rather than a tolerance. Approximate
index behaviour is measured in E06, not pinned by a test that would need a
magic-number threshold.

Slow or environment-dependent tests, if added, take the `@pytest.mark.slow`
marker (registered in `pyproject.toml`) and are excluded from CI with
`pytest -m "not slow"`.
