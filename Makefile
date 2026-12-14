PYTHON ?= python3
PYTHONPATH := src
export PYTHONPATH

.PHONY: test run

test:
	python -m pytest -q

run:
	python -m powdaa
