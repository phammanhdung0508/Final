.PHONY: build demo demo-assistant demo-chatgpt test test-smoke

build:
	npm --prefix frontend run build

demo: build
	backend/.venv/bin/python -m uvicorn backend.store_api:demo --factory --host 127.0.0.1 --port 8766

demo-assistant: export FRETLINE_ASSISTANT=local
demo-assistant: demo

demo-chatgpt: build
	backend/.venv/bin/python -B -m backend.operator_demo

test: build
	bash tests/verify-store.sh

test-smoke:
	npm --prefix frontend run test:browser -- --grep 'launches the configured Chromium'
