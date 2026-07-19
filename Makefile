.PHONY: install test lint demo benchmark serve

install:
	python -m pip install -e ".[dev]"

test:
	python -m pytest -q

lint:
	python -m ruff check .

demo:
	python -m neuromorphic_event_backend.cli generate-demo --config configs/synthetic_demo.yaml

benchmark:
	python -m neuromorphic_event_backend.cli benchmark --config configs/synthetic_demo.yaml

serve:
	python -m neuromorphic_event_backend.cli serve --config configs/online_inference.yaml

