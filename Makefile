.PHONY: install test train explain all
install:
	pip install -r requirements.txt
test:
	python -m pytest -q
train:
	python scripts/run_pipeline.py
explain:
	python scripts/run_explanations.py
all: train explain
