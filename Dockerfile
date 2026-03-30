# Sharded FAISS + mpi4py: Open MPI must be present at runtime for multi-process simulation.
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

COPY pyproject.toml README.md ./
COPY src ./src
COPY scripts ./scripts
COPY configs ./configs

# Install CPU torch first so sentence-transformers does not pull CUDA wheels (~GB on some platforms).
RUN pip install --upgrade pip && \
    pip install torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install .

RUN chmod +x /app/scripts/docker_mpi_sim.sh

# Default cache inside the image working tree (writable volume in compose/k8s).
ENV HF_HOME=/app/.cache/huggingface

CMD ["python", "--version"]
