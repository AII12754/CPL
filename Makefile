.PHONY: proto install dev test clean

proto:
	@echo "Generating gRPC Python stubs..."
	bash scripts/generate_proto.sh

install:
	pip install -e .

dev:
	pip install -e ".[dev]"

test:
	pytest tests/ -v

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
	rm -rf build dist *.egg-info
