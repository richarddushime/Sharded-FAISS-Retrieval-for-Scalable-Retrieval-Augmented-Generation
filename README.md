# Sharded FAISS Retrieval for Scalable Retrieval-Augmented Generation

This project designs and benchmarks a horizontally sharded vector retrieval layer for Retrieval-Augmented
Generation, building a distributed index and top-k merging pipeline based on a production-grade vector engine (FAISS) and embedding services (e.g., Hugging
Face models via Hugging Face). Each node stores a partition of the embedding corpus and executes parallel approximate nearest-neighbor queries, while
an MPI-style gather/merge stage returns global top-k results; experiments vary index types (IVF, HNSW), partition strategies, and network conditions to mea-
sure latency, recall, throughput, and cost per query. The expected outcome is a set of communication-efficient partitioning and merge algorithms plus empirical
scaling laws that inform RAG deployments on commodity clusters and cloud instances.
