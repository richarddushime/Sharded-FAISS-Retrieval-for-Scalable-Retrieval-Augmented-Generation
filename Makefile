# Top-level entry points for the artifact. `make help` lists everything.
#
# macOS note: torch and the faiss-cpu wheel ship separate OpenMP runtimes, which
# can abort with "OMP: Error #15". OMP_GUARD is prepended to targets that load
# both, and is a no-op on Linux and inside the container.
PYTHON  ?= python3
VENV    := .venv
PY      := $(VENV)/bin/python
DATASET ?= scifact
SHARDS  ?= 1,2,4

UNAME := $(shell uname -s)
ifeq ($(UNAME),Darwin)
OMP_GUARD := KMP_DUPLICATE_LIB_OK=TRUE
else
OMP_GUARD :=
endif

.PHONY: help setup test lint fmt smoke full figures paper docker-sim dashboard freeze clean

help:
	@echo "Setup"
	@echo "  make setup          create $(VENV) and install the package with dev extras"
	@echo "  make freeze         re-pin requirements.lock.txt from the current venv"
	@echo ""
	@echo "Verify (offline, no model download)"
	@echo "  make test           run the pytest suite"
	@echo "  make lint           ruff check"
	@echo "  make smoke          full offline reproduction tier"
	@echo ""
	@echo "Reproduce (needs network on first run)"
	@echo "  make full           measure on this machine  [DATASET=$(DATASET) SHARDS=$(SHARDS)]"
	@echo "  make docker-sim     the same, in a Linux container with Open MPI"
	@echo ""
	@echo "Outputs"
	@echo "  make figures        regenerate paper/figures/ from results/"
	@echo "  make paper          figures + pdflatex -> paper/main.pdf"
	@echo "  make dashboard      serve the observability UI on :5050"

setup:
	$(PYTHON) -m venv $(VENV)
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -e ".[dev]"
	@echo "Ready. Next: make smoke"

test:
	@$(OMP_GUARD) $(PY) -m pytest

lint:
	$(PY) -m ruff check src scripts tests paper

fmt:
	$(PY) -m ruff check --fix src scripts tests paper

smoke:
	@$(OMP_GUARD) bash scripts/reproduce_all.sh smoke

full:
	@$(OMP_GUARD) bash scripts/reproduce_all.sh full $(DATASET) $(SHARDS)

figures:
	$(PY) paper/gen_assets.py

paper:
	$(MAKE) -C paper PYTHON=$(abspath $(PY))

docker-sim:
	docker compose run --rm mpi-sim 4

dashboard:
	$(PY) -m pip install -q -e ".[dashboard]"
	$(PY) dashboard/app.py

# Records the exact environment a result set was produced in. Keep the editable
# install out of the lock file: it pins a commit hash that changes every commit
# and makes the file unusable with `pip install -r` on a fresh clone.
freeze:
	@$(PY) -m pip freeze --exclude-editable > requirements.lock.txt
	@echo "wrote requirements.lock.txt"

clean:
	rm -rf .pytest_cache .ruff_cache
	find . -name '__pycache__' -type d -prune -exec rm -rf {} +
	$(MAKE) -C paper clean
