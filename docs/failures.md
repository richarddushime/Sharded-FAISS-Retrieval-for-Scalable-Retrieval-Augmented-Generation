# Failures and fixes

Problems met while scaling the corpus from scifact (5,183 docs) to trec-covid (171,332) on an
Apple M4 with 16 GB, macOS. The ids are cited from scripts and other docs.

| Id | Symptom | Cause | Fix |
|---|---|---|---|
| F1 | Index build in a container embeds 14 docs/s (native: 187–212) | `docker/compose.multinode.yml` sets `OMP_NUM_THREADS=2`, right for queries, wrong for bulk embedding | Build indexes natively and mount them; only the query path needs the container |
| F2 | Build hangs at ~2% CPU with `OMP_NUM_THREADS=8` | torch and faiss-cpu each bundle `libomp`; with `KMP_DUPLICATE_LIB_OK=TRUE` and > 1 thread the runtimes livelock | Set **both** `OMP_NUM_THREADS=1` and `KMP_DUPLICATE_LIB_OK=TRUE`; one thread is also faster (212 docs/s) |
| F3 | Build at ~8% CPU, "unauthenticated requests to the HF Hub" | sentence-transformers revalidates the cached model online | `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` once the model is cached |
| F4 | Exit 139 (SIGSEGV) at 100,000 docs | Same runtime clash as F2, crashing instead of hanging | As F2 |
| F5 | Full build swaps heavily (7.9 of 9.2 GB swap) | `build_index.py` holds the whole corpus in memory; the Docker VM held another 7.7 GB | Stop Docker during builds. Streaming the build would remove the RAM bound; it is not implemented. To change only S, re-partition the stored `vectors.npy`/`ids.npy` instead of re-embedding (seconds vs ~40 min) |
| F6 | Shard directories present while a build still runs | Left over from an earlier 50,000-doc build | Check `len(np.load(shard/'ids.npy'))` against N/S, not directory existence |
| F7 | Containers and data gone | `docker compose down -v` removes the named volumes | Use `docker compose stop` to pause; `down -v` only to dispose |

Build configuration that worked on the Apple M4 (16 GB, macOS) with Docker stopped. The
single-thread settings are needed on macOS, where torch and faiss-cpu each ship an OpenMP
runtime (F2):

```bash
OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE TOKENIZERS_PARALLELISM=false \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python scripts/build_index.py --input-jsonl <corpus> --out <dir> \
    --shards 4 --index-kind ivf_flat --omp-threads 1 --batch-size 128
```
