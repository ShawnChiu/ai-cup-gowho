# Thin convenience wrapper for the dev laptop.
# All real logic lives in `python -m gowho.cli`, so the Windows training box can
# call the same commands without needing make.
#
# miniforge here is the pacman package at /opt/miniforge and is NOT on PATH
# until you run `conda init zsh` once. Until then, use:
#   source /opt/miniforge/etc/profile.d/conda.sh && conda activate gowho

CONDA_SH := /opt/miniforge/etc/profile.d/conda.sh
ARCHIVE  ?= $(HOME)/Downloads/aicup2026_go_training\(1\).tar.xz
PY       := python -m gowho.cli

.PHONY: help env install data dataset splits eval-split ngram smoke train test lint fmt hooks clean

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

env: ## create the conda env (run once)
	. $(CONDA_SH) && conda env create -f environment.yml

install: ## install torch (cpu) + the package in editable mode
	pip install -r requirements-torch-cpu.txt
	pip install -e .

hooks: ## install pre-commit hooks
	pre-commit install

data: ## extract the competition archive into data/raw/
	bash scripts/prepare_data.sh $(ARCHIVE)

dataset: ## pack data/raw CSVs into the memmap store
	$(PY) build-dataset --config configs/data.yaml

splits: ## assign players to train/val/test (8:1:1, stratified)
	$(PY) make-splits --config configs/local_eval.yaml

eval-split: ## build the val + test mock candidate pools and questions
	$(PY) make-eval --config configs/local_eval.yaml

ngram: ## run the opening-ngram baseline against the local eval
	$(PY) ngram --config configs/ngram.yaml

smoke: ## end-to-end CPU smoke run (small subset, no GPU)
	$(PY) train --config configs/smoke.yaml

train: ## full training run (intended for the 3070 Ti box)
	$(PY) train --config configs/baseline_cnn.yaml

test: ## run the test suite
	pytest

lint: ## ruff check
	ruff check src tests

fmt: ## format
	black src tests && ruff check --fix src tests

clean: ## drop caches and packed data (keeps data/raw)
	rm -rf .pytest_cache .ruff_cache data/processed/* data/interim/*
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
