run:
	docker build -t yubi-illiquid . && docker run --rm yubi-illiquid

local:
	pip install -r requirements.lock && PYTHONPATH=src python -m pytest -q && PYTHONPATH=src python -m illiquid_valuation

test:
	PYTHONPATH=src python -m pytest -q
