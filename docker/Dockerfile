# Sharded FAISS + mpi4py. Open MPI must be present at runtime for the
# multi-rank simulation, so this cannot be a slim/alpine base.
#
# Build context is the repository root (see docker-compose.yml):
#   docker build -f docker/Dockerfile -t sharded-faiss-retrieval:local .
FROM python:3.12-bookworm

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TOKENIZERS_PARALLELISM=false

RUN apt-get update && apt-get install -y --no-install-recommends \
    openmpi-bin \
    libopenmpi-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependency metadata first so the expensive pip layer is cached across edits
# to the sources below.
COPY pyproject.toml README.md ./
COPY src ./src

# CPU torch ahead of everything else, or sentence-transformers resolves CUDA
# wheels and the image grows by several GB.
RUN pip install --upgrade pip && \
    pip install torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install ".[dev]"

# Artifact surface: the drivers, the specs they implement, the tests that verify
# them, the paper's figure generator, and the committed evidence. Without these
# the container can run a benchmark but cannot reproduce or check anything.
COPY scripts     ./scripts
COPY tests       ./tests
COPY experiments ./experiments
COPY configs     ./configs
COPY results     ./results
COPY paper       ./paper
COPY Makefile    ./Makefile

RUN chmod +x /app/scripts/*.sh

# Default cache inside the image working tree (a writable volume in compose/k8s).
ENV HF_HOME=/app/.cache/huggingface

# Verify the offline artifact tier at build time: a container that ships a
# failing correctness suite should never be produced in the first place.
RUN python -m pytest -q

CMD ["bash", "scripts/reproduce_all.sh", "smoke"]
