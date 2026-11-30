.PHONY: build demo test test-smoke

build:
	npm --prefix frontend run build

demo: build
	backend/.venv/bin/python -m uvicorn backend.store_api:demo --factory --host 127.0.0.1 --port 8766

test: build
	bash tests/verify-store.sh

test-smoke:
	npm --prefix frontend run test:browser -- --grep 'launches the configured Chromium'
