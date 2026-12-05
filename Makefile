.PHONY: run test bench ui docker-run

run:
	PYTHONPATH=src python -m bond_engine run

test:
	PYTHONPATH=src pytest

bench:
	PYTHONPATH=src python -m bond_engine benchmark --n-bonds 50000

ui:
	PYTHONPATH=src python -m bond_engine serve --port 8000

docker-run:
	docker build -t yubi-bond-engine . && docker run --rm yubi-bond-engine
